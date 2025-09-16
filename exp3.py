from typing import List

def generate_ngrams(text: str, n: int) -> List[str]:
    """
    Generate n-grams from a given text.
    
    Args:
        text (str): The input text string.
        n (int): The size of the n-gram (e.g., 1=unigram, 2=bigram, etc.)
    
    Returns:
        List[str]: A list of n-grams as strings.
    """
    # Preprocess: lowercase + split into words
    words = text.lower().split()
    
    # Generate n-grams
    ngrams = [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]
    
    return ngrams


# Example usage:
sentence = "I love playing garba"
print("Unigrams:", generate_ngrams(sentence, 1))
print("Bigrams:", generate_ngrams(sentence, 2))
print("Trigrams:", generate_ngrams(sentence, 3))
