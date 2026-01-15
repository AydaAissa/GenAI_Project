"""Streamlit frontend for the Modular RAG system - Phase 4 Clean Version"""

import streamlit as st
import requests
import os
import json
from pathlib import Path
import pandas as pd

# API configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Page configuration
st.set_page_config(
    page_title="Modular RAG System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS - Clean Design
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #0066cc;
        text-align: center;
        margin-bottom: 1rem;
    }
    .section-title {
        font-size: 1.5rem;
        font-weight: bold;
        color: #0066cc;
        border-bottom: 2px solid #0066cc;
        padding-bottom: 0.5rem;
    }
    .source-box {
        background-color: #f5f7fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 3px solid #0066cc;
    }
    .metric-box {
        background-color: #f9fafb;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e5e7eb;
    }
    .info-text {
        color: #666;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">Modular RAG System - Phase 4</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("Settings & Info")
    
    # Query settings
    st.subheader("Query Configuration")
    top_k = st.slider("Number of sources", min_value=1, max_value=10, value=5)
    similarity_threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05
    )
    
    st.markdown("---")
    
    # System info
    st.subheader("System Status")
    try:
        response = requests.get(f"{API_URL}/health")
        if response.status_code == 200:
            data = response.json()
            st.success("API Connected")
            
            if data.get("vector_store_stats"):
                stats = data["vector_store_stats"]
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Chunks", stats.get("num_chunks", 0))
                with col2:
                    st.metric("Embedding Dim", stats.get("embedding_dimension", 0))
        else:
            st.error("API Error")
    except Exception as e:
        st.error("Cannot connect to API")
    
    st.markdown("---")
    
    # Document management
    st.subheader("Documents")
    try:
        response = requests.get(f"{API_URL}/documents")
        if response.status_code == 200:
            docs_data = response.json()
            st.metric("Total Documents", docs_data.get("total", 0))
            
            if docs_data.get("documents"):
                st.write("Uploaded Documents:")
                for doc in docs_data["documents"]:
                    with st.expander(f"{doc['filename'][:30]}..."):
                        st.write(f"**ID:** {doc['doc_id']}")
                        st.write(f"**Size:** {doc['size']} chars")
                        st.write(f"**Loaded:** {doc['loaded_at'][:19]}")
                        
                        if st.button(f"Delete", key=f"del_{doc['doc_id']}"):
                            del_response = requests.delete(f"{API_URL}/documents/{doc['doc_id']}")
                            if del_response.status_code == 200:
                                st.success("Document deleted!")
                                st.rerun()
                            else:
                                st.error("Error deleting document")
    except Exception as e:
        st.warning("Could not load documents")

# Main content tabs
tab1, tab2, tab3 = st.tabs(["Query & Search", "Upload Document", "Management"])

# Tab 1: Query & Search
with tab1:
    st.markdown('<div class="section-title">Search & Query</div>', unsafe_allow_html=True)
    
    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="What would you like to know?",
        key="query_input"
    )
    
    # Update and Search buttons
    col1, col2, col3 = st.columns([1, 1, 8])
    with col1:
        search_button = st.button("Search", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("Clear", use_container_width=True)
    
    if search_button or clear_button:
        if clear_button:
            st.rerun()
        
        if search_button and query:
            with st.spinner("Processing your query..."):
                try:
                    # Send query to API
                    response = requests.post(
                        f"{API_URL}/query",
                        json={
                            "query": query,
                            "top_k": top_k,
                            "similarity_threshold": similarity_threshold
                        }
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        
                        # Display answer
                        st.markdown('<div class="section-title">Answer</div>', unsafe_allow_html=True)
                        st.markdown(f"**{data['answer']}**")
                        
                        st.markdown("---")
                        
                        # Display sources
                        if data.get("sources"):
                            st.markdown(f"**Sources ({data['num_sources']})**")
                            
                            for i, source in enumerate(data["sources"], 1):
                                with st.expander(f"Source {i} - Relevance: {source['score']:.3f}"):
                                    st.markdown(f"**Chunk ID:** {source['chunk_id']}")
                                    st.markdown(f"**Relevance Score:** {source['score']:.3f}")
                                    st.markdown("**Content:**")
                                    st.info(source['text'])
                                    
                                    if source.get('metadata'):
                                        st.markdown("**Metadata:**")
                                        st.json(source['metadata'])
                        else:
                            st.warning("No sources found for this query.")
                    else:
                        st.error(f"Error: {response.status_code} - {response.text}")
                
                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")
        
        elif search_button and not query:
            st.warning("Please enter a question first.")

# Tab 2: Upload Document
with tab2:
    st.markdown('<div class="section-title">Upload Documents</div>', unsafe_allow_html=True)
    
    st.markdown("""
    Upload documents to add them to the knowledge base. Supported formats:
    - PDF (.pdf)
    - Text (.txt)
    - Word (.docx)
    """)
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['pdf', 'txt', 'docx'],
        help="Upload a document to add to the knowledge base"
    )
    
    if uploaded_file is not None:
        # Display file info
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Filename", uploaded_file.name)
        with col2:
            st.metric("Size", f"{uploaded_file.size / 1024:.2f} KB")
        
        if st.button("Upload and Process", type="primary"):
            with st.spinner("Uploading and processing document..."):
                try:
                    # Reset file pointer to beginning
                    uploaded_file.seek(0)
                    
                    # Prepare file for upload
                    files = {
                        "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
                    }
                    
                    # Send file to API
                    response = requests.post(f"{API_URL}/upload", files=files)
                    
                    if response.status_code == 200:
                        data = response.json()
                        
                        st.success(f"{data['message']}")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Document ID", data.get('doc_id', 'N/A')[:20] + "...")
                        with col2:
                            st.metric("Filename", data.get('filename', 'N/A')[:20] + "...")
                        with col3:
                            st.metric("Chunks Created", data.get('num_chunks', 0))
                    else:
                        error_detail = response.json() if response.headers.get('content-type') == 'application/json' else response.text
                        st.error(f"Error uploading document: {error_detail}")
                
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# Tab 3: Management
with tab3:
    st.markdown('<div class="section-title">System Management</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Refresh Statistics", use_container_width=True):
            st.rerun()
    
    with col2:
        if st.button("Clear Cache", use_container_width=True):
            try:
                response = requests.post(f"{API_URL}/clear-cache")
                if response.status_code == 200:
                    st.success("Cache cleared successfully")
                    st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")

# PHASE 4: QUALITY & OPTIMIZATION DASHBOARD
st.markdown("---")
st.markdown('<div class="section-title">Quality & Optimization</div>', unsafe_allow_html=True)

# Phase 4 tabs
phase4_col1, phase4_col2 = st.columns([1, 1])

with phase4_col1:
    st.subheader("Quality Evaluation")
    
    eval_query = st.text_input(
        "Query",
        value="What is artificial intelligence?",
        key="eval_query"
    )
    
    eval_response = st.text_area(
        "Response",
        value="Artificial intelligence is the simulation of human intelligence by machines.",
        height=80,
        key="eval_response"
    )
    
    if st.button("Evaluate Response", key="eval_btn", use_container_width=True):
        try:
            response = requests.get(
                f"{API_URL}/api/v1/evaluate",
                params={
                    "query": eval_query,
                    "response": eval_response,
                    "model": "gpt-4"
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                eval_data = data["evaluation"]
                scores = eval_data["quality_scores"]
                
                # Display quality scores in columns
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Overall", f"{scores['overall']:.2f}")
                with col2:
                    st.metric("Relevance", f"{scores['relevance']:.2f}")
                with col3:
                    st.metric("Coherence", f"{scores['coherence']:.2f}")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Response Quality", f"{scores['response_quality']:.2f}")
                with col2:
                    st.metric("Completeness", f"{scores['completeness']:.2f}")
                with col3:
                    st.metric("Fluency", f"{scores['fluency']:.2f}")
                
                # Performance metrics
                st.markdown("**Performance Metrics**")
                perf = eval_data["performance_metrics"]
                st.metric("Latency", f"{perf['latency_ms']:.1f}ms")
                
                # Cost metrics
                st.markdown("**Cost Metrics**")
                cost = eval_data["cost_metrics"]
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Tokens Used", f"{cost['total_tokens']}")
                with col2:
                    st.metric("Cost", f"${cost['cost_usd']:.4f}")
                
                st.success("Evaluation complete!")
            else:
                st.error(f"Evaluation failed: {response.json()}")
        
        except Exception as e:
            st.error(f"Error: {str(e)}")


with phase4_col2:
    st.subheader("Optimization & Benchmarking")
    
    st.markdown("**Cache Configuration**")
    cache_strategy = st.selectbox(
        "Strategy",
        ["LRU", "LFU", "FIFO", "TTL"],
        key="cache_strategy"
    )
    cache_size = st.slider(
        "Size (MB)",
        100, 5000, 1000,
        step=100,
        key="cache_size"
    )
    
    st.markdown("**Batch Processing**")
    enable_batching = st.checkbox("Enable", value=True)
    if enable_batching:
        batch_size = st.slider(
            "Batch Size",
            1, 100, 10,
            key="batch_size"
        )
    
    # Run benchmark
    if st.button("Run Benchmark", key="benchmark_btn", use_container_width=True):
        try:
            response = requests.post(
                f"{API_URL}/api/v1/benchmark",
                json=[
                    "What is machine learning?",
                    "Explain deep learning",
                    "How do neural networks work?"
                ]
            )
            
            if response.status_code == 200:
                data = response.json()
                summary = data["summary"]
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Queries Tested", summary["total_queries"])
                with col2:
                    st.metric("Avg Quality", f"{summary['avg_quality']:.2f}")
                with col3:
                    st.metric("Avg Latency", f"{summary['avg_latency_ms']:.1f}ms")
                
                # Results table
                st.markdown("**Benchmark Results**")
                results_df = pd.DataFrame(data["benchmark_results"])
                st.dataframe(results_df, use_container_width=True)
                
                st.success("Benchmark complete!")
            else:
                st.error(f"Benchmark failed: {response.json()}")
        
        except Exception as e:
            st.error(f"Error: {str(e)}")

# Statistics and Recommendations section
st.markdown("---")

stats_col1, stats_col2 = st.columns([1, 1])

with stats_col1:
    st.subheader("System Statistics")
    
    if st.button("Refresh Stats", key="stats_btn", use_container_width=True):
        try:
            response = requests.get(f"{API_URL}/api/v1/stats")
            
            if response.status_code == 200:
                data = response.json()
                stats_data = {
                    "evaluation": data.get("evaluation", {}),
                    "optimization": data.get("optimization", {})
                }
                
                # Display evaluation stats
                if stats_data["evaluation"]:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(
                            "Total Evaluations",
                            stats_data["evaluation"].get("total_evaluations", 0)
                        )
                    with col2:
                        st.metric(
                            "Avg Quality",
                            f"{stats_data['evaluation'].get('avg_quality', 0):.2f}"
                        )
                    with col3:
                        st.metric(
                            "Avg Latency (ms)",
                            f"{stats_data['evaluation'].get('avg_latency_ms', 0):.1f}"
                        )
                
                # Display optimization stats
                if stats_data["optimization"]:
                    st.markdown("**Optimization Stats**")
                    st.json(stats_data["optimization"])
                
                st.success("Statistics retrieved!")
            else:
                st.error(f"Failed to get statistics: {response.json()}")
        
        except Exception as e:
            st.error(f"Error: {str(e)}")


with stats_col2:
    st.subheader("Recommendations")
    
    if st.button("Get Recommendations", key="recommendations_btn", use_container_width=True):
        try:
            response = requests.get(f"{API_URL}/api/v1/recommendations")
            
            if response.status_code == 200:
                data = response.json()
                recommendations = data.get("recommendations", [])
                
                if recommendations:
                    st.markdown(f"**Found {len(recommendations)} Recommendations**")
                    for i, rec in enumerate(recommendations, 1):
                        # Handle both string and dict recommendations
                        rec_text = rec if isinstance(rec, str) else str(rec)
                        rec_preview = (rec_text[:50] + "...") if len(rec_text) > 50 else rec_text
                        with st.expander(f"#{i}: {rec_preview}"):
                            st.write(rec)
                else:
                    st.info("No recommendations at this time. System is optimized!")
                
                st.success("Recommendations retrieved!")
            else:
                st.error(f"Failed to get recommendations: {response.json()}")
        
        except Exception as e:
            st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; font-size: 0.9rem;'>
        <p>Modular RAG System v1.0 - Phase 4 | Built with FastAPI & Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)