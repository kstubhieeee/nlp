import nltk 
from nltk.tokenize import word_tokenize 
from nltk.tag import tnt 
from nltk.corpus import indian 

# ------------------------------- 
# Download necessary NLTK resources 
# ------------------------------- 
nltk.download('punkt') 
nltk.download('punkt_tab')   # <-- Add this line
nltk.download('averaged_perceptron_tagger') 
nltk.download('indian') 
nltk.download('averaged_perceptron_tagger_eng')


# ------------------------------- 
# 1. POS Tagging (English – Simple sentence) 
# ------------------------------- 
print("1. English Example 1") 
text1 = word_tokenize("The quick brown fox jumps over the lazy dog") 
print(nltk.pos_tag(text1)) 

# ------------------------------- 
# 2. POS Tagging (English – Ambiguous case) 
# ------------------------------- 
print("\n2. English Example 2") 
text2 = word_tokenize("Time flies like an arrow") 
print(nltk.pos_tag(text2)) 

# ------------------------------- 
# 3. POS Tagging (Hindi) 
# ------------------------------- 
def hindi_model(): 
    train_data = indian.tagged_sents('hindi.pos') 
    tnt_pos_tagger = tnt.TnT() 
    tnt_pos_tagger.train(train_data) 
    return tnt_pos_tagger 

print("\n3. Hindi Example") 
hindi_text = "राम स्कूल जा रहा है"  
hindi_model_obj = hindi_model() 
hindi_tagged = hindi_model_obj.tag(nltk.word_tokenize(hindi_text)) 
print(hindi_tagged) 

# ------------------------------- 
# 4. POS Tagging (Marathi) 
# ------------------------------- 
def marathi_model(): 
    train_data = indian.tagged_sents('marathi.pos') 
    tnt_pos_tagger = tnt.TnT() 
    tnt_pos_tagger.train(train_data) 
    return tnt_pos_tagger 

print("\n4. Marathi Example") 
marathi_text = "सीमा बाजारात भाजी घेते"   
marathi_model_obj = marathi_model() 
marathi_tagged = marathi_model_obj.tag(nltk.word_tokenize(marathi_text)) 
print(marathi_tagged)
