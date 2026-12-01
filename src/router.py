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
    "step by step",
    "design",
    "architecture",
    "debug",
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
        lower_prompt = prompt.lower()
        word_count = len(lower_prompt.split())
        score = 0

        if word_count > 40:
            score += 2
        elif word_count > 20:
            score += 1
        elif word_count <= 8:
            score -= 1

        keyword_hits = 0
        for keyword in COMPLEX_KEYWORDS:
            if keyword in lower_prompt:
                keyword_hits += 1
        score += min(keyword_hits, 3)

        for start in SIMPLE_STARTS:
            if lower_prompt.startswith(start):
                score -= 1
                break

        simple_similarity = float(np.max(self.simple_embeddings @ embedding))
        complex_similarity = float(np.max(self.complex_embeddings @ embedding))
        difference = complex_similarity - simple_similarity

        if difference > 0.05:
            score += 1
        elif difference < -0.05:
            score -= 1

        if score >= 2:
            return "complex", score
        return "simple", score
