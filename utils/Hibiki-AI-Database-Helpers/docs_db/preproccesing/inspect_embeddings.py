import os
import pickle
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

#paths needed for input/output files
current_directory = os.path.dirname(__file__)
pickle_file_directory = os.path.join(current_directory, '../..', 'Primary_Database')
output_directory = os.path.join(current_directory, '..', 'processed_data')

# ensure the output directory exists, create if not
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

#Set the path for the 'context_embeddings.pkl' file
pickle_file_path = os.path.join(pickle_file_directory, "context_embeddings.pkl")
with open(pickle_file_path, "rb") as file:
    data = pickle.load(file)
    if isinstance(data, tuple) and len(data) == 2:
        metadata, conversation_and_embeddings = data
    else:
        conversation_and_embeddings = data 

#extract the chunk text, embeddings, and source information
context_chunks = []
context_embeddings = []
context_sources = []

#Here, we unpack tuples assumed to be in the order: (embedding, text, source)
for section_embedding in conversation_and_embeddings:
    embedding, text, source = section_embedding
    context_chunks.append(text)
    context_embeddings.append(embedding)
    context_sources.append(source)



#Display the context chunks, sources, and embeddings in a table and save them as JSON and CSV
#To Do: We probably don't need all these, maybe just one.
def display_and_save_data(chunks, embeddings, sources):
    df = pd.DataFrame({
        "Embedding": [json.dumps(embed) for embed in embeddings],
        "Chunk": chunks,
        "Source": sources
    })
    
    #Display first few rows
    pd.set_option("display.max_colwidth", 100)
    print(df.head())

    #Save combined chunks, sources and embeddings as CSV
    df.to_csv(os.path.join(output_directory, "chunks_embeddings.csv"), index=False)
    print("Chunks, sources and embeddings saved to chunks_embeddings.csv.")

    #Save combined chunks, sources and embeddings as JSON
    with open(os.path.join(output_directory, "chunks_embeddings.json"), "w", encoding="utf-8") as json_file:
        json.dump(df.to_dict(orient="records"), json_file, indent=4)
    print("Chunks, sources and embeddings saved to chunks_embeddings.json.")

    #Save chunks and sources only as CSV
    df_chunks = pd.DataFrame({"Chunk": chunks, "Source": sources})
    df_chunks.to_csv(os.path.join(output_directory, "chunks_only.csv"), index=False)
    print("Chunks and sources saved to chunks_only.csv.")

    #Save chunks and sources only as JSON
    with open(os.path.join(output_directory, "chunks_only.json"), "w", encoding="utf-8") as json_file:
        json.dump(df_chunks.to_dict(orient="records"), json_file, indent=4)
    print("Chunks and sources saved to chunks_only.json.")
    
    #Save embeddings only as CSV
    df_embeddings = pd.DataFrame({"Embedding": [json.dumps(embed) for embed in embeddings]})
    df_embeddings.to_csv(os.path.join(output_directory, "embeddings_only.csv"), index=False)
    print("Embeddings saved to embeddings_only.csv.")

    #Save embeddings only as JSON
    with open(os.path.join(output_directory, "embeddings_only.json"), "w", encoding="utf-8") as json_file:
        json.dump(df_embeddings.to_dict(orient="records"), json_file, indent=4)
    print("Embeddings saved to embeddings_only.json.")









#Visualize embeddings
def visualize_embeddings(embeddings, method="pca"):
    if method == "pca":
        reducer = PCA(n_components=2)
        fig_filename = "Figure_1_PCA.png"
    elif method == "tsne":
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        fig_filename = "Figure_2_tSNE.png"
    else:
        raise ValueError("Unsupported method. Choose 'pca' or 'tsne'.")

    embeddings_matrix = np.array(embeddings)
    reduced_embeddings = reducer.fit_transform(embeddings_matrix)

    plt.figure(figsize=(8, 6))
    plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], alpha=0.7, s=50)
    plt.title(f"{method.upper()} Visualization of Embeddings")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.grid()
    plt.savefig(os.path.join(output_directory, fig_filename))  # Save the figure to a file
    plt.show()
    print(f"{method.upper()} plot saved as {fig_filename}")


display_and_save_data(context_chunks, context_embeddings, context_sources)
visualize_embeddings(context_embeddings, method="pca")
visualize_embeddings(context_embeddings, method="tsne")
