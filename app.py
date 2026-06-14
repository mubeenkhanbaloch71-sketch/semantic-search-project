import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
import sys

# ---------------- LOAD DATA ----------------
data = pd.read_csv("dataset/products.csv")

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Create ChromaDB client
client = chromadb.Client()
collection = client.get_or_create_collection(name="products")

# Reset DB (safe reload)
if collection.count() > 0:
    client.delete_collection("products")
    collection = client.get_or_create_collection(name="products")

# Generate embeddings
embeddings = model.encode(data["description"].tolist())

# Store embeddings
for i in range(len(data)):
    collection.add(
        documents=[data["description"][i]],
        embeddings=[embeddings[i].tolist()],
        ids=[str(data["id"][i])]
    )

# ---------------- SEARCH FUNCTION ----------------
def search_products(query, category="All"):

    filtered_data = data
    if category != "All":
        filtered_data = data[data["category"] == category]

    query_embedding = model.encode([query])

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=5
    )

    output = []

    for i in range(len(results['ids'][0])):

        product_id = int(results['ids'][0][i])
        product_match = filtered_data[filtered_data["id"] == product_id]

        if len(product_match) == 0:
            continue

        product = product_match.iloc[0]

        output.append({
            "name": product["name"],
            "category": product["category"],
            "brand": product["brand"],
            "ram": product["ram"],
            "storage": product["storage"],
            "processor": product["processor"],
            "gpu": product["gpu"],
            "battery": product["battery"],
            "display": product["display"],
            "description": product["description"],
            "price": product["price"],
            "score": results['distances'][0][i]
        })

    return output

# ---------------- STREAMLIT FRONTEND ----------------
def run_streamlit():
    import streamlit as st

    st.set_page_config(page_title="AI Product Search", layout="wide")
    st.title("🔍 AI Semantic Product Search")

    category = st.selectbox("Select Category", ["All", "Mobile", "Laptop"])
    query = st.text_input("Search Products")

    st.write("💡 Try: gaming laptop, camera phone, student laptop")

    if st.button("Search"):

        if query.strip() == "":
            st.warning("Please enter a search query")
        else:
            results = search_products(query, category)

            st.subheader("Results")

            for product in results:
                st.markdown(f"## 🔹 {product['name']}")
                st.write("Category:", product["category"])
                st.write("Brand:", product["brand"])
                st.write("RAM:", product["ram"])
                st.write("Storage:", product["storage"])
                st.write("Processor:", product["processor"])
                st.write("GPU:", product["gpu"])
                st.write("Battery:", product["battery"])
                st.write("Display:", product["display"])
                st.write("Description:", product["description"])
                st.write("Price:", product["price"], "PKR")
                st.write("Score:", round(product["score"], 3))
                st.write("---")

# ---------------- SEARCH PRODUCT IN TERMINAL ----------------
def run_terminal():
    print("\n🔍 AI Product Search (Terminal Mode)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Enter product search: ")

        if query.lower() == "exit":
            break

        category = input("Category (All/Mobile/Laptop): ")

        results = search_products(query, category)

        print("\nRESULTS:\n")

        for p in results:
            print("Name:", p["name"])
            print("Category:", p["category"])
            print("Price:", p["price"])
            print("Score:", round(p["score"], 3))
            print("-" * 30)

# ---------------- MAIN ----------------
if __name__ == "__main__":

    # If streamlit is running → use UI
    if "streamlit" in sys.modules:
        run_streamlit()
    else:
        run_terminal()