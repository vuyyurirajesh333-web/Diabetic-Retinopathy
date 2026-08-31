import json
import os
from datetime import datetime
from src.grading.ordinal import grade_with_ordinal
from src.quality.utils import load_image, resize_image


FEEDBACK_DB_PATH = "outputs/feedback_database.json"

def load_feedback_db():
    """Load existing feedback from JSON file."""
    if os.path.exists(FEEDBACK_DB_PATH):
        with open(FEEDBACK_DB_PATH, 'r') as f:
            return json.load(f)
    else:
        return []

def save_feedback_db(feedback_list):
    """Save feedback list to JSON file."""
    os.makedirs(os.path.dirname(FEEDBACK_DB_PATH), exist_ok=True)
    with open(FEEDBACK_DB_PATH, 'w') as f:
        json.dump(feedback_list, f, indent=2)

def simulate_doctor_review(ai_grade, ai_probs):
    """
    Simulate a doctor's decision.
    For demo, we randomly choose: accept, override to a different grade, or request recapture.
    In real system, this would be actual doctor input.
    """
    import random
    # Randomly decide
    decision = random.choice(["accept", "override", "recapture"])
    if decision == "accept":
        corrected_grade = ai_grade
        comment = "Doctor accepted AI prediction."
    elif decision == "override":
        # Doctor may choose a different grade (for demo, shift by ±1 with 50% chance)
        shift = random.choice([-1, 1])
        corrected_grade = max(0, min(4, ai_grade + shift))
        comment = f"Doctor overrode AI prediction from {ai_grade} to {corrected_grade}."
    else:  # recapture
        corrected_grade = None
        comment = "Doctor requested recapture due to poor quality or uncertainty."
    return decision, corrected_grade, comment

def run_feedback_loop(image_path):
    """
    Full human-in-the-loop feedback simulation:
    1. AI predicts grade and confidence.
    2. Doctor reviews and makes decision.
    3. Feedback stored.
    4. Show feedback database summary.
    """
    # Load image
    img = resize_image(load_image(image_path))

    # 1. AI prediction
    print("\n--- AI Prediction ---")
    ai_result = grade_with_ordinal(img)
    ai_grade = ai_result["grade"]
    ai_probs = ai_result["probabilities"]
    ai_confidence = float(ai_probs[ai_grade])
    print(f"AI predicted: Level {ai_grade} ({ai_result['grade_name']})")
    print(f"Confidence: {ai_confidence*100:.1f}%")

    # 2. Doctor review (simulated)
    print("\n--- Doctor Review ---")
    decision, corrected_grade, comment = simulate_doctor_review(ai_grade, ai_probs)
    print(f"Doctor decision: {decision}")
    print(f"Comment: {comment}")

    # 3. Store feedback
    feedback_entry = {
        "timestamp": datetime.now().isoformat(),
        "image_path": image_path,
        "ai_grade": ai_grade,
        "ai_confidence": ai_confidence,
        "doctor_decision": decision,
        "corrected_grade": corrected_grade,
        "comment": comment
    }
    feedback_list = load_feedback_db()
    feedback_list.append(feedback_entry)
    save_feedback_db(feedback_list)

    # 4. Show feedback database summary
    print("\n--- Feedback Database Summary ---")
    print(f"Total feedback entries: {len(feedback_list)}")
    accept_count = sum(1 for entry in feedback_list if entry["doctor_decision"] == "accept")
    override_count = sum(1 for entry in feedback_list if entry["doctor_decision"] == "override")
    recapture_count = sum(1 for entry in feedback_list if entry["doctor_decision"] == "recapture")
    print(f"Accepted: {accept_count}")
    print(f"Overridden: {override_count}")
    print(f"Recapture requested: {recapture_count}")
    print("Feedback stored for future model improvement (not auto-retrained in demo).")