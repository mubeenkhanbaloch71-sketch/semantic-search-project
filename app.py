import streamlit as st
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# Page config
st.set_page_config(page_title="AI Product Search", layout="wide")

# Title
st.title("🔍 AI Semantic Product Search")
st.caption("All prices are in PKR")

# Load dataset
data = pd.read_csv("dataset/products.csv")

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Create ChromaDB client
client = chromadb.Client()

# Create or get collection
collection = client.get_or_create_collection(name="products")

# Reset database to avoid duplicates (only first run effect)
if collection.count() > 0:
    client.delete_collection("products")
    collection = client.get_or_create_collection(name="products")

# Generate embeddings
embeddings = model.encode(data["description"].tolist())

# Store data in vector DB
for i in range(len(data)):
    collection.add(
        documents=[data["description"][i]],
        embeddings=[embeddings[i].tolist()],
        ids=[str(data["id"][i])]
    )

# ---------------- UI SECTION ----------------

# Category filter
category = st.selectbox("Select Category", ["All", "Mobile", "Laptop"])

# Search input
query = st.text_input("Search Products")

# Suggestions
st.write("💡 Try: gaming laptop, camera phone, student laptop")

# Search button
if st.button("Search"):

    # Handle empty input
    if query.strip() == "":
        st.warning("⚠️ Please enter a search query")
    else:

        # Filter data if category selected
        filtered_data = data
        if category != "All":
            filtered_data = data[data["category"] == category]

        # Convert query into embedding
        query_embedding = model.encode([query])

        # Search database
        results = collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=5
        )

        st.subheader("🔎 Search Results")

        # Show results
        for i in range(len(results['ids'][0])):

            product_id = int(results['ids'][0][i])

            # Match product from filtered data
            product_match = filtered_data[filtered_data["id"] == product_id]

            if len(product_match) == 0:
                continue

            product = product_match.iloc[0]

            # UI Display
            st.markdown(f"## 🔹 {product['name']}")

            st.write("📂 Category:", product["category"])
            st.write("🏷 Brand:", product["brand"])

            st.write("💾 RAM:", product["ram"])
            st.write("📦 Storage:", product["storage"])

            st.write("⚙️ Processor:", product["processor"])
            st.write("🎮 GPU:", product["gpu"])

            st.write("🔋 Battery:", product["battery"])
            st.write("🖥 Display:", product["display"])

            st.write("📝 Description:", product["description"])

            st.write("💰 Price:", product["price"], "PKR")

            # Similarity score
            distance = results['distances'][0][i]
            st.write("📊 Similarity Score:", round(distance, 3))

            st.write("---")