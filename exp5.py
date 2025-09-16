import nltk
from nltk import pos_tag, RegexpParser

# Download required resources once (you can comment these lines after first run)
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

text = "Messi is the Greatest of All time".split()
print("After Split:", text)

tokens_tag = pos_tag(text)
print("After Token:", tokens_tag)

patterns = """mychunk:{<NN.?>*<VBD.?>*<JJ.?>*<CC>?}"""
chunker = RegexpParser(patterns)
print("After Regex:", chunker)

output = chunker.parse(tokens_tag)
print("After Chunking:", output)
print("\nTree View:")
print(output.pformat())    


# ---------------- Part 2: Entity Recognition using Chunking ----------------
text2 = "Messi is the greatest"
tokens2 = nltk.word_tokenize(text2)
print("\nTokens:", tokens2)

tag2 = nltk.pos_tag(tokens2)
print("POS Tags:", tag2)

grammar = "NP: {<DT>?<JJ>*<NN>}"
cp = nltk.RegexpParser(grammar)
result = cp.parse(tag2)
print("Chunked Tree:", result)
print("\nTree View:")
print(result.pformat())
