import os
import time
import globals
from utils.question_helpers import generate_questions, is_non_placeholder, ask_question
from utils.test_threshold import run_qna_stop_test, gpu_testing
from collections import deque
import json
from pathlib import Path

service_root = Path(
    os.environ.get(
        "HIBIKI_SERVICE_ROOT",
        Path(__file__).resolve().parents[3] / "service",
    )
)
persona_meta_path = service_root / "data" / globals.PERSONA_NAME / "persona_meta.json"
meta = json.loads(persona_meta_path.read_text(encoding="utf-8"))

PROMPT = f"""
You are generating thoughtful, respectful questions for {meta['name']},
{meta['description']}.
Write them as if you are a curious interviewer or student speaking directly
to him in a conversation.
"""


def run_qna_loop():
    """
      Main question–answer–scoring loop.

    This function repeatedly:
      1. Generates a batch of questions from the configured prompt.
      2. Sends each question to the backend service to get an answer.
      3. Tracks how many answers are *non-placeholder* within a sliding window.
      4. Stops early if the configured `AGENT_THRESHOLD` is reached within `WINDOW_SIZE` recent answers.
    """
    last_window = deque(maxlen=globals.WINDOW_SIZE) #Last 10 questions
    total_asked = 0 #total number of questions asked so far.
    total_non_placeholder = 0 #cumulative count of non-placeholder answers.


    while True:
        # 1) Generate a batch of questions (no topic; uses your prompt)
        questions = generate_questions(
            PROMPT,
            num=globals.BATCH_SIZE,
        )
        if not questions:
            print("[Info] No questions generated. Stopping.")
            break
    
        # 2) Ask each question; record responses into rolling window
        for q in questions:
            total_asked += 1
            print(f"\n[{total_asked}] Asking: {q}")
            answer, sources, match = ask_question(q)
            time.sleep(5) # to avoid multiple instances of Qdrant CLient

            non_placeholder = is_non_placeholder(answer)
            last_window.append(non_placeholder)
            if non_placeholder:
                total_non_placeholder += 1
                print("Answer (non-placeholder):", answer)

                if sources:
                    print("Sources:", sources)
                if match:
                    print("Matches:", match)
            else:
                print("Answer is Placeholder:", answer)

            # 3) Check stopping rule on the rolling window
            if len(last_window) == globals.WINDOW_SIZE:
                count_non_placeholder = sum(last_window)
                print(f"[Stats] Last {globals.WINDOW_SIZE}: {count_non_placeholder} non-placeholder "
                      f"(threshold to stop: {globals.AGENT_THRESHOLD})")
                if count_non_placeholder >= globals.AGENT_THRESHOLD:
                    print("\nStopping: reached target — "
                          f"{count_non_placeholder}/{globals.WINDOW_SIZE} non-placeholder responses.")
                    return  # end the loop immediately

        # 4) Just wait between batches
        if globals.WAIT_TIME > 0:
            print(f"\n[Info] Waiting {globals.WAIT_TIME}s before the next batch…")
            time.sleep(globals.WAIT_TIME)


if __name__ == "__main__":
    #Testing Loops
   #run_qna_stop_test()
   #gpu_testing()

    #Actual Loop
    run_qna_loop()
