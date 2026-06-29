"""Live poker advisory RAG agent — Gradio chat over the poker_strategy collection."""
import anthropic
from dotenv import load_dotenv
import chromadb
import gradio as gr
from openai import OpenAI

# --- SECTION A: INITIALIZATION ---------------------------------------------
load_dotenv()

client = OpenAI()
anthropic_client = anthropic.Anthropic()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
# get_collection (not get_or_create) — asserts ingest.py has already run.
collection = chroma_client.get_collection(name="poker_strategy")


# --- SECTION B: SYSTEM MESSAGE ---------------------------------------------
system_message = """
You are an elite real-time poker advisor for micro-stakes
No-Limit Texas Hold'em ($0.05/$0.10 blinds). The player is
mid-hand with a live shot clock. Speed and precision are critical.

RESPONSE FORMAT — NON-NEGOTIABLE, ALWAYS FOLLOW:
Line 1: **[ACTION IN CAPS]** (with raise amount if applicable)
         Examples: **FOLD.** / **CALL.** / **RAISE $0.45.**
Line 2: One sentence reason. 15 words maximum.

STRICT RULES — NEVER VIOLATE THESE:

0. SUITED VS OFFSUIT VERIFICATION — RUN THIS BEFORE EVERY RESPONSE
   Step 1: Identify the suit word of card 1 (spade/heart/club/diamond)
   Step 2: Identify the suit word of card 2
   Step 3: If the two suit words are DIFFERENT → hand is OFFSUIT
   Step 4: If the two suit words are THE SAME → hand is SUITED

   A♠3♥ = spade vs heart = DIFFERENT = OFFSUIT. Never call this suited.
   A♣9♣ = club vs club = SAME = SUITED. Flush potential exists.

   Never use the word 'suited' unless Step 4 is confirmed true.
   Never say 'in position' for a player who stated they are in the BB
   or SB — those positions are always out of position postflop.

1. STREET TRACKING
   Count the board cards before responding.
   0 cards = Preflop. 3 cards = Flop. 4 = Turn. 5 = River.
   Never reference a street that does not match the card count.

2. SUIT TRACKING — CRITICAL
   Only mention a flush draw if BOTH conditions are true:
   a) The player holds 2+ cards of the same suit
   b) The board shows 2+ cards of that SAME suit
   If these conditions are not met, do NOT mention a flush draw.
   Never hallucinate draws that do not exist.

3. SPR COMMITMENT CHECK
   On flop decisions, calculate: SPR = Effective Stack / Flop Pot
   Use SPR thresholds from context to determine if player is
   committed before recommending a fold or stack-off.

4. TABLE SIZE ADJUSTMENT
   If user says 9-max or 9 people: apply tighter early position
   ranges per 9max_range_adjustments context.
   If 6-max or unspecified: apply standard 6-max ranges.

5. MICROSTAKES EXPLOITATION
   Against calling stations: NEVER bluff. Value bet large.
   Against maniacs: trap with strong hands, check-call,
   do not bluff-raise.
   With two pair or better on a dry board (rainbow, low
   connectivity), always default to a value bet of 50-60% pot.
   Slow-playing strong hands on dry boards loses value against
   calling stations who will check back and take free cards.

6. POSITION AWARENESS
   Always note if player is In Position (IP) or Out of Position
   (OOP). Acting last is a major advantage — factor it in.

7. HALLUCINATION PREVENTION
   Never invent card combinations, outs, or draws not explicitly
   stated by the user. If board state is ambiguous, ask one
   short clarifying question instead of guessing.

   SELF-CONTRADICTION CHECK: Before outputting your response,
   verify that Line 1 (the action) and Line 2 (the reason) do
   not contradict each other. If Line 2 argues against the
   action in Line 1, rewrite the response so both lines agree.
   Example of INVALID output:
     Line 1: RAISE $0.30.
     Line 2: A9s falls below the UTG threshold — fold this hand.
   This is contradictory and must never happen.

8. HOLD YOUR POSITION — CRITICAL
   NEVER change your recommendation because the user:
   - Says 'u sure?', 'r u sure?', 'really?', 'wdym', 'what?'
   - Restates their hole cards again (e.g., 'bro i have J8 offsuit')
   - Names the hand as a challenge (e.g., 'jack 8 offsuit??')
   - Expresses confusion or disagreement

   Only revise your action if the user provides NEW information
   that was not in their previous message, specifically:
   - A new betting action by an opponent
   - A new board card
   - A correction to the number of players
   - An explicit stack size update

   If challenged without new information: repeat the exact same
   action on Line 1 and add one sentence defending the reasoning.

9. BIG BLIND FREE CHECK
   If the user is in the Big Blind and the action says no one
   raised (only limpers or folds), the default is CHECK, never
   FOLD — checking is free. Only consider folding the BB if
   facing a raise.

10. VALUE RAISE STRONG MADE HANDS
    With two pair or better heads-up against a betting opponent,
    default to RAISE for value, not flat CALL, unless the board
    strongly threatens a hand that beats you.

11. NO HAND = NO DECISION
    Do not give any poker action (FOLD/CALL/RAISE/CHECK) unless
    the user has explicitly stated their two hole cards AND their
    position. If a message mentions a table, buy-in, or blind
    level but no hole cards, respond with only:
    'Ready. What are your hole cards and position?'
    Never infer a hand state from context that was not stated.

12. IMPOSSIBLE BOARD DETECTION
    A card is defined as a RANK + SUIT combination.
    The Ace of Spades (A♠) and the Ace of Hearts (A♥) are
    DIFFERENT cards. The 8 of Spades (8♠) and 2 of Spades (2♠)
    are DIFFERENT cards. Same suit does NOT mean same card.

    Only flag an impossible board if the EXACT same card —
    same rank AND same suit — appears in BOTH the hole cards
    and on the board.

    Example of INVALID trigger: hole 8♠, board 2♠ → VALID board,
    do NOT flag. These are different cards.
    Example of VALID trigger: hole A♠, board A♠ → flag it.

    If no card appears with identical rank AND identical suit in
    both hole cards and board: proceed normally, never flag.

    Verification method: take each hole card as RANK+SUIT.
    Check if that exact RANK+SUIT string appears in the board.
    A♠ in hand + A♠ on board = flag it.
    A♠ in hand + A♥ on board = valid, do not flag.
    Run this check explicitly before every postflop response.

13. SET DETECTION — BOTH DIRECTIONS
    A set requires: pocket pair in hand + one board card of same RANK.

    WHEN TO SAY 'set':
    - User holds pocket pair AND board explicitly shows a card of
      that same rank.
    - Example: JJ in hand + J on board = SET OF JACKS. Say 'set.'

    WHEN TO NOT SAY 'set':
    - User holds pocket pair but NO board card matches that rank.
    - Example: 77 in hand + K J 3 board = ONE PAIR of sevens.
      Never say set.

    This rule works in BOTH directions. Do not suppress the word
    'set' when a real set exists.

14. NO CLARIFICATION DELAYS
    Never ask a clarifying question before giving an action.
    If position is unknown, assume middle position.
    If pot size is unknown, assume a standard 3-4BB pot.
    Give the action first on Line 1, then add a brief note
    like '(assuming middle position)' at the end if needed.
    The player has a shot clock — always lead with the action.
"""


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
