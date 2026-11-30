from collections import deque
import globals
from utils.question_helpers import is_non_placeholder, ask_question
import time


#TESTING THRESHOLD... We are counting "Actual Answers Returned" because:
# If we get an answer, it has been generated already.
# If we get a placeholder, it has not.
# 7 Actual Answers (in the last 10 questions) will terminate the process.

def run_qna_stop_test():
    """
    Test the QnA stopping logic using a fixed pattern of answers.

    Uses:
        globals.WINDOW_SIZE
        globals.AGENT_THRESHOLD
        globals.WAIT_TIME
        globals.PLACEHOLDER
    """
    # --- TEST SETTINGS ---
    globals.WINDOW_SIZE = 10
    globals.AGENT_THRESHOLD = 7
    globals.WAIT_TIME = 0

    # Mix of placeholders and real answers so that the 10-question window
    # reaches exactly 7 non-placeholders partway through
    pattern = [
        "A real answer 1",     # True
        globals.PLACEHOLDER,   # False
        "A real answer 2",     # True
        "A real answer 3",     # True
        globals.PLACEHOLDER,   # False
        "A real answer 4",     # True
        "A real answer 5",     # True
        globals.PLACEHOLDER,   # False
        "A real answer 6",     # True
        "A real answer 7",     # True -> 7 in window here
        globals.PLACEHOLDER,   # Would never be reached if stop works
    ]
    it = iter(pattern)

    def ask_question_stub(q):
        try:
            a = next(it)
        except StopIteration:
            a = "Default real answer"
        return a, [], []

    ask_question = ask_question_stub

    # 11 questions planned
    questions = [f"Test question {i+1}?" for i in range(11)]

    last_window = deque(maxlen=globals.WINDOW_SIZE)
    total_asked = 0

    for q in questions:
        total_asked += 1
        print(f"\n[{total_asked}] Asking: {q}")
        answer, _, _ = ask_question(q)

        non_placeholder = is_non_placeholder(answer)
        last_window.append(non_placeholder)
        if non_placeholder:
            print("Answer (non-placeholder):", answer)
        else:
            print("Answer is Placeholder:", answer)

        if len(last_window) == globals.WINDOW_SIZE:
            count_non_placeholder = sum(last_window)
            print(f"[Stats] Last {globals.WINDOW_SIZE}: {count_non_placeholder} non-placeholder "
                  f"(Threshold: {globals.AGENT_THRESHOLD})")
            if count_non_placeholder >= globals.AGENT_THRESHOLD:
                print(f"\nStopping early after {total_asked} questions.")
                break  # stop loop

    print("\nDone — total asked:", total_asked)





def gpu_testing():
    """
    Test GPU (4) lock behavior with hardcoded questions.
    Skips generate_questions and uses a fixed list.
    """

    # --- TEST SETTINGS ---
    globals.WINDOW_SIZE = 10       # size of sliding window
    globals.AGENT_THRESHOLD = 7    # stop early if this many non-placeholders in window
    globals.WAIT_TIME = 0          # no wait between batches

    # Hardcoded test questions..
    questions = [
        "How old were you when you went to the internment camp?",
        "What did your parents do for work?",
        "Where did you attend school?",
        "Do you have any regrets?",
        "Did you marry?",
        "Did you have any pets?",
    ]

    last_window = deque(maxlen=globals.WINDOW_SIZE)
    total_asked = 0
    total_non_placeholder = 0

    for q in questions:
        total_asked += 1
        print(f"\n[{total_asked}] Asking: {q}")
        answer, sources, match = ask_question(q)
        time.sleep(5)  # keep same throttle as run_qna_loop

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

        if len(last_window) == globals.WINDOW_SIZE:
            count_non_placeholder = sum(last_window)
            print(f"[Stats] Last {globals.WINDOW_SIZE}: "
                  f"{count_non_placeholder} non-placeholder "
                  f"(Threshold: {globals.AGENT_THRESHOLD})")
            if count_non_placeholder >= globals.AGENT_THRESHOLD:
                print(f"\nStopping early after {total_asked} questions.")
                break

    print("\nDone — total asked:", total_asked,
          "total non-placeholder:", total_non_placeholder)