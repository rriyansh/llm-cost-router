import re

import numpy as np

SIMPLE_EXAMPLES = [
    "What is the capital of France?",
    "Who wrote Romeo and Juliet?",
    "Translate hello to Spanish",
    "What is 12 plus 30?",
    "Define the word photosynthesis",
    "What day comes after Monday?",
    "Give me a synonym for happy",
    "Hi, how are you?",
]

COMPLEX_EXAMPLES = [
    "Explain step by step how to design a scalable microservices architecture",
    "Compare the trade-offs between SQL and NoSQL databases for a large e-commerce platform",
    "Analyze the causes of the 2008 financial crisis and evaluate the policy responses",
    "Write and optimize an algorithm to find the shortest path in a weighted graph",
    "Debug this code and explain why the recursion causes a stack overflow",
    "Prove that the square root of 2 is irrational",
    "Create a detailed strategy to migrate a monolith application to the cloud",
    "Derive the time complexity of merge sort and justify each step",
]

COMPLEX_KEYWORDS = [
    "explain",
    "analyze",
    "analyse",
    "compare",
    "comparison",
    "step by step",
    "design",
    "architecture",
    "debug",
    "refactor",
    "optimize",
    "algorithm",
    "prove",
    "derive",
    "trade-off",
    "tradeoff",
    "implement",
    "evaluate",
    "pros and cons",
    "strategy",
    "difference between",
    "in detail",
    "detailed",
    "why",
]

SIMPLE_STARTS = [
    "what is",
    "who is",
    "who was",
    "who wrote",
    "when did",
    "when was",
    "where is",
    "define",
    "translate",
    "capital of",
]

COMPLEX_SCORE_NEEDED = 2
SPECIALIZED = re.compile(
    r"\b(?:medical|diagnos(?:is|e)|dosage|legal advice|investment advice|"
    r"production incident|security incident|code review|detailed|long-form)\b", re.I
)
QUICK_TASK = re.compile(r"^(?:hi|hello|hey|thanks)[.!? ]*$|^(?:give me a synonym|capital of)\b", re.I)



class QueryRouter:
    def __init__(self, embed_function):
        self.embed_function = embed_function
        self.simple_embeddings = np.array(
            [embed_function(text) for text in SIMPLE_EXAMPLES], dtype=np.float32
        )
        self.complex_embeddings = np.array(
            [embed_function(text) for text in COMPLEX_EXAMPLES], dtype=np.float32
        )

    def classify(self, prompt, embedding):
        prompt = prompt.strip()
        lower_prompt = prompt.lower()
        word_count = len(lower_prompt.split())
        score = 0
        reasons = []

        if word_count > 40:
            score += 2
            reasons.append(f"Long prompt ({word_count} words): +2")
        elif word_count > 20:
            score += 1
            reasons.append(f"Medium-long prompt ({word_count} words): +1")
        elif word_count <= 8:
            score -= 1
            reasons.append(f"Short prompt ({word_count} words): -1")

        cleaned = re.sub(r"[^a-z0-9\- ]", " ", lower_prompt)
        padded = " " + " ".join(cleaned.split()) + " "
        found_keywords = []
        for keyword in COMPLEX_KEYWORDS:
            if " " + keyword + " " in padded:
                found_keywords.append(keyword)
        if len(found_keywords) > 0:
            points = min(len(found_keywords), 3)
            score += points
            shown = ", ".join(found_keywords[:3])
            reasons.append(f"Complex keywords found ({shown}): +{points}")

        if "```" in prompt:
            score += 2
            reasons.append("Contains a code block: +2")

        if prompt.count("?") >= 2:
            score += 1
            reasons.append("Asks more than one question: +1")

        for start in SIMPLE_STARTS:
            if lower_prompt == start or lower_prompt.startswith(start + " "):
                score -= 1
                reasons.append(f"Starts like a simple question ('{start}'): -1")
                break

        simple_similarity = float(np.max(self.simple_embeddings @ embedding))
        complex_similarity = float(np.max(self.complex_embeddings @ embedding))
        difference = complex_similarity - simple_similarity

        if difference > 0.05:
            score += 1
            reasons.append("Meaning is closer to the complex examples: +1")
        elif difference < -0.05:
            score -= 1
            reasons.append("Meaning is closer to the simple examples: -1")

        # Short isn't the same as cheap: an ambiguous or sensitive specialized
        # prompt stays on the stronger tier. Keep obvious lookups and greetings fast.
        likely_quick = bool(QUICK_TASK.search(prompt)) or any(
            lower_prompt == start or lower_prompt.startswith(start + " ") for start in SIMPLE_STARTS
        )
        if "```" in prompt or SPECIALIZED.search(prompt):
            route = "complex"
            reasons.append("Explicit code or specialist context: keep the stronger tier.")
        elif score >= COMPLEX_SCORE_NEEDED:
            route = "complex"
        elif word_count <= 20 and (likely_quick or difference < -0.1):
            route = "simple"
        else:
            route = "complex"
            reasons.append("No clear quick-task signal: keep the stronger tier.")
        reasons.append(
            f"Final score {score} (complex needs {COMPLEX_SCORE_NEEDED} or more)"
        )
        return route, score, reasons
