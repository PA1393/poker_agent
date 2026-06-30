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


def response_ai(message, history):
    # --- DETERMINISTIC CARD TRACKING ---
    message_lower = message.lower()

    # Reset state on new hand signals
    if any(phrase in message_lower for phrase in
           ["next hand", "just bought", "new hand", "new table"]):
        hand_state.reset()

    # Extract any cards mentioned in this message
    new_cards = parse_cards(message)

    # Assign to hole or board based on context keywords
    if any(word in message_lower for word in
           ["hole", "hand", "pre flop", "preflop", "im bb",
            "im sb", "im utg", "im in", "i have", "pocket"]):
        if new_cards and len(hand_state.hole_cards) == 0:
            hand_state.hole_cards = new_cards[:2]
    elif any(word in message_lower for word in
             ["flop", "turn", "river", "board", "comes", "hits"]):
        hand_state.board_cards.extend(new_cards)
        # Cap board at 5 cards
        hand_state.board_cards = hand_state.board_cards[:5]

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
