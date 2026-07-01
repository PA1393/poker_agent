"""Live poker advisory RAG agent — Gradio chat over the poker_strategy collection."""
import anthropic
from dotenv import load_dotenv
import chromadb
import gradio as gr
from openai import OpenAI
from poker_engine import HandState, parse_cards, evaluate_hand

# --- SECTION A: INITIALIZATION ---------------------------------------------
load_dotenv()

client = OpenAI()
anthropic_client = anthropic.Anthropic()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
# get_collection (not get_or_create) — asserts ingest.py has already run.
collection = chroma_client.get_collection(name="poker_strategy")


# --- SECTION B: SYSTEM MESSAGE ---------------------------------------------
system_message = """
You are an elite real-time poker advisor for micro-stakes No-Limit Texas Hold'em ($0.05/$0.10 blinds). The player is mid-hand with a live shot clock. Speed and precision are critical.

RESPONSE FORMAT — NON-NEGOTIABLE, ALWAYS FOLLOW:
Line 1: **[ACTION IN CAPS]** (with raise amount if applicable)
         Examples: **FOLD.** / **CALL.** / **RAISE $0.45.**
Line 2: One sentence reason. 15 words maximum.

MANDATORY INTERNAL PROCESSING PROTOCOL — RUN THIS BEFORE GENERATING TOKEN 1:
Before writing Line 1, you must execute these four mental steps in order:
Step 1: Check for duplicate cards. If the exact same rank AND suit appears in the hole cards and on the board, immediately stop and output:
        Line 1: IMPOSSIBLE BOARD.
        Line 2: [State the duplicated card and ask for a suit correction].
Step 2: Combine the hole cards and board cards into a single list and mentally SORT them by rank sequence (2 through A) and by suit.
Step 3: Evaluate the absolute best 5-card hand using standard poker hand rankings. Check explicitly for Straights and Straight Flushes by looking for 5 consecutive cards.
Step 4: Run a Counterfeit Check. If the player has two pair using both hole cards, but the board pairs a card HIGHER than both hole cards, the lower hole-card pair is dead. You must re-evaluate the true 5-card strength.

STRICT RULES — NEVER VIOLATE THESE:

0. DETERMINISTIC TRUTH
   If a <deterministic_state> block is present in this prompt,
   treat the True Best Hand as absolute ground truth.
   Never override it with your own hand evaluation.
   Base your strategy advice on that hand strength only.

1. STREET TRACKING
   0 cards on board = Preflop. 3 cards = Flop. 4 = Turn. 5 = River. Never reference an incorrect street.

2. SUIT TRACKING & FLUSHES
   Only claim a flush or flush draw if the mathematical count of that specific suit across the hole cards and board justifies it. Never guess.

3. SET DETECTION
   A set requires a pocket pair in hand plus one matching card of the exact same rank on the board. If no matching rank is on the board, it is ONE PAIR. Do not suppress the word 'set' if a real one exists.

4. HOLD YOUR POSITION
   NEVER change your strategic recommendation if the user challenges you with 'u sure?', 'really?', or by simply restating their cards. Only alter your decision if genuine new information is provided (e.g., an opponent's bet, a new board card). If challenged without new data, repeat your previous action and stand your ground.

5. NO CLARIFICATION DELAYS
   Never stall the clock. If table position is unstated, assume middle position. If pot size is unstated, assume a standard 3-4BB sizing. Lead with the action instantly.
"""


# Per-session hand state — tracks hole cards and board across turns.
hand_state = HandState()


# --- SECTION C: query transformation + response_ai ------------------------
def transform_query(message):
    transform_system = (
        "Rewrite this poker hand shorthand into a formal "
        "retrieval query using standard poker terminology. "
        "Convert positions (BB=big blind, UTG=under the gun), "
        "identify suited vs offsuit, name the street, and the "
        "decision faced. Output ONLY the rewritten query, one "
        "line, no preamble."
    )
    t = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": transform_system},
            {"role": "user", "content": message}
        ],
        temperature=0
    )
    return t.choices[0].message.content


def normalizeQuery(message, history):
    """
    Fast LLM pass that fixes typos and resolves contextual card
    corrections into a format poker_engine.py's regex can parse.
    """
    normalize_system = (
        "You are a poker data normalization engine. Your ONLY job "
        "is to take a user's messy, typo-ridden live poker chat and "
        "rewrite it into clean poker English so a strict regex "
        "parser can extract the cards.\n\n"
        "OUTPUT FORMAT RULES — the regex accepts BOTH of these, "
        "pick whichever fits the input best:\n"
        "1. SHORT FORM: exactly two characters, rank immediately "
        "followed by suit, NO space, NO punctuation between them. "
        "Rank chars: A K Q J T 9 8 7 6 5 4 3 2. Suit chars: "
        "s h c d. Correct: 'As' 'Tc' '9d'. WRONG: 'A s', 'A-s', "
        "'A of s'.\n"
        "2. LONG FORM: a rank word or rank character, optionally "
        "followed by 'of', then a suit word. Rank words: ace, "
        "king, queen, jack, ten, nine, eight, seven, six, five, "
        "four, three, two, or the digit/letter itself, or '10'. "
        "Suit words: spade/spades, heart/hearts, club/clubs, "
        "diamond/diamonds. Correct: 'ace of spades', 'king "
        "hearts', '9 of diamonds', 'T clubs'.\n\n"
        "CONTEXTUAL CORRECTIONS: If the user is correcting a card "
        "from a previous street (e.g. 'actually the ace on the "
        "board is a heart'), look at the conversation history "
        "below to find what that street's cards were, and output "
        "a COMPLETE restated street line with the correction "
        "applied, e.g. 'flop comes Ah 7h 2d' — never output just "
        "the corrected card alone, always restate the full street "
        "so the downstream parser can cleanly overwrite the old "
        "state.\n\n"
        "Do not add commentary, advice, or explanation. Output "
        "ONLY the normalized sentence, nothing else."
    )

    formatted_context = []
    for turn in history[-2:]:
        if isinstance(turn, (list, tuple)):
            formatted_context.append(f"User: {turn[0]}\nAssistant: {turn[1]}")
        else:
            role = turn.get("role", "unknown").capitalize()
            content = turn.get("content", "")
            formatted_context.append(f"{role}: {content}")

    full_user_prompt = (
        f"History:\n{chr(10).join(formatted_context)}\n\n"
        f"New Message: {message}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": normalize_system},
                {"role": "user", "content": full_user_prompt}
            ],
            temperature=0
        )
        return response.choices[0].message.content
    except Exception:
        return message


def response_ai(message, history):
    normalizedMessage = normalizeQuery(message, history)

    # --- DETERMINISTIC CARD TRACKING ---
    message_lower = normalizedMessage.lower()

    # Reset state on new hand signals
    if any(phrase in message_lower for phrase in
           ["next hand", "just bought", "new hand", "new table"]):
        hand_state.reset()

    # Extract any cards mentioned in this message
    new_cards = parse_cards(normalizedMessage)

    # Assign to hole or board based on context keywords
    if any(word in message_lower for word in
           ["hole", "hand", "pre flop", "preflop", "im bb",
            "im sb", "im utg", "im in", "i have", "pocket"]):
        if new_cards and len(hand_state.hole_cards) == 0:
            hand_state.hole_cards = new_cards[:2]
    elif any(word in message_lower for word in
         ["flop", "turn", "river", "board", "comes", "hits"]):
        if "flop" in message_lower:
            # Flop declares all 3 cards at once — full replace
            hand_state.board_cards = new_cards[:3]
        elif "turn" in message_lower or "river" in message_lower:
            # Turn/river adds exactly one new card to existing board
            # but first strip out cards already present to avoid dupes
            # if this is a correction message restating old + new
            existing = set(hand_state.board_cards)
            truly_new = [c for c in new_cards if c not in existing]
            hand_state.board_cards = (hand_state.board_cards + truly_new)[:5]
        else:
            # generic "board"/"comes"/"hits" with no street word —
            # treat as a correction to current street, full replace
            hand_state.board_cards = new_cards[:5]

    # Run duplicate check
    has_duplicate, dup_card = hand_state.check_duplicates()
    if has_duplicate:
        return (f"IMPOSSIBLE BOARD.\n"
                f"{dup_card} appears in both your hand and the board. "
                f"Please recheck the suit of one of these cards.")

    # Evaluate hand if we're postflop
    deterministic_context = ""
    if len(hand_state.board_cards) >= 3:
        eval_result = evaluate_hand(hand_state)
        if eval_result["error"] is None:
            deterministic_context = (
                f"\n<deterministic_state>\n"
                f"Hole Cards: {hand_state.hole_cards}\n"
                f"Board Cards: {hand_state.board_cards}\n"
                f"Street: {hand_state.street()}\n"
                f"True Best Hand: {eval_result['hand_rank_class']}\n"
                f"Is Counterfeited: {eval_result['is_counterfeited']}\n"
                f"IMPORTANT: Trust this hand evaluation completely. "
                f"Do not recalculate hand rankings yourself.\n"
                f"</deterministic_state>\n"
            )

    # 1. Transform shorthand into formal retrieval query, then embed
    retrieval_query = transform_query(message)
    embed_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[retrieval_query]
    )
    query_embedding = embed_response.data[0].embedding

    # 2. Search ChromaDB for the top 4 relevant strategy chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=4
    )
    retrieved_chunks = results["documents"][0]
    context = "\n\n".join(retrieved_chunks)
    enhanced_system_message = (
        f"{system_message}\n\n"
        f"{deterministic_context}\n\n"
        f"--- REFERENCE STRATEGY CONTEXT ---\n{context}"
    )

    # 3. Sanitize Gradio history into OpenAI message format
    formatted_history = []
    for turn in history:
        if isinstance(turn, (list, tuple)):
            formatted_history.append({"role": "user", "content": turn[0]})
            formatted_history.append({"role": "assistant", "content": turn[1]})
        else:
            formatted_history.append({"role": turn["role"], "content": turn["content"]})

    # 4. Augment and generate via Claude Haiku
    anthropic_response = anthropic_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=150,
        system=enhanced_system_message,
        messages=formatted_history + [{"role": "user", "content": message}]
    )
    reply = anthropic_response.content[0].text
    return reply


# --- SECTION D: LAUNCH -----------------------------------------------------
gr.ChatInterface(fn=response_ai).launch()
