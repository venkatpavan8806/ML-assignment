Cricket Sarcasm Detection using Word Vectorization

This project explores how different word vectorization techniques impact the performance of sarcasm detection in cricket-related tweets. We compare both traditional NLP methods and deep learning embeddings to understand their effectiveness on structured and real-world data.

Objective:

Detect sarcasm in cricket tweets
Compare multiple vectorization techniques
Analyze trade-offs between accuracy, speed, and generalization

Dataset: 

Name: Cricket Sarcasm Combined Dataset 
Size: 6000 tweets 
Classes:  
Sarcastic (40%) 
Genuine (60%)

Experimental Setup: 
Train on v3 dataset 
Test on v2 dataset 
Ensures no data leakage (cross-version evaluation) 

Preprocessing Steps: 
Lowercasing 
URL removal 
Mentions & hashtag removal 
Punctuation cleaning 
Stopword removal 
Stemming 

Models & Techniques: 

🔹Conventional Methods 
Bag of Words (BoW) + Logistic Regression / SVM 
TF-IDF + Logistic Regression / SVM 

🔹Embedding-Based Methods 
Word2Vec (approximated using LSA)
GloVe (log-PPMI + SVD)
BERT (benchmark results)
