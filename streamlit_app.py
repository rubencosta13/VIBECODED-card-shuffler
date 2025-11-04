"""Streamlit UI for training and parameter tuning.

Features:
- Interactive parameter selection
- Training progress visualization
- Results browser
- Best permutations view
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import time
from pathlib import Path

import torch

from shuffle_nn.db import TrainingDB, TrainingRun
from shuffle_nn.torch_model import TorchShuffleNet
from scripts.train import train


def plot_fitness_history(db: TrainingDB, run_id: int):
    """Plot training and validation fitness over time."""
    history = db.get_run_history(run_id)
    if not history:
        return None
    
    df = pd.DataFrame(history, columns=[
        "epoch", "iteration", "train_fitness", "val_fitness", "loss"
    ])
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["train_fitness"],
        name="Train Fitness",
        line=dict(color="blue")
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["val_fitness"],
        name="Val Fitness",
        line=dict(color="red")
    ))
    fig.update_layout(
        title="Training Progress",
        xaxis_title="Iteration",
        yaxis_title="Fitness",
        hovermode="x unified"
    )
    return fig


def main():
    st.title("Deck Shuffle Training UI")
    st.sidebar.header("Parameters")

    # Parameter inputs
    deck_size = st.sidebar.slider("Deck Size", 8, 52, 52)
    hidden_size = st.sidebar.slider("Hidden Size", 32, 512, 128, 32)
    num_layers = st.sidebar.slider("Number of Layers", 2, 5, 3)
    noise_dim = st.sidebar.slider("Noise Dimension", 8, 64, 16)
    
    batch_size = st.sidebar.number_input("Batch Size", 4, 128, 32)
    learning_rate = st.sidebar.number_input("Learning Rate", 1e-5, 1e-1, 1e-3, format="%.5f")
    epochs = st.sidebar.number_input("Epochs", 1, 100, 10)
    iterations = st.sidebar.number_input("Iterations per Epoch", 10, 1000, 100)
    
    loss_type = st.sidebar.selectbox(
        "Loss Type",
        ["mse_norm", "mse", "pairwise"],
        index=0
    )

    # Initialize DB
    db = TrainingDB()

    # Show best runs
    st.header("Best Runs")
    best_runs = db.get_best_runs(5)
    if best_runs:
        df_best = pd.DataFrame([run.to_dict() for run in best_runs])
        df_best = df_best[["run_id", "deck_size", "hidden_size", "best_fitness", "loss_type"]]
        st.dataframe(df_best)

    # Training section
    st.header("Training")
    if st.button("Start Training"):
        # Create run
        run = TrainingRun(
            deck_size=deck_size,
            noise_dim=noise_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            iterations_per_epoch=iterations,
            loss_type=loss_type
        )
        run_id = db.create_run(run)
        
        # Progress bar and metrics
        progress = st.progress(0)
        col1, col2 = st.columns(2)
        train_metric = col1.empty()
        val_metric = col2.empty()
        
        # Training plot
        plot_container = st.empty()
        
        start_time = time.time()
        
        try:
            # Train with progress updates
            for epoch in range(1, epochs + 1):
                for it in range(1, iterations + 1):
                    # TODO: Update this when we modify the training loop
                    # This is a placeholder for now
                    train_fit = 0.5 + (epoch * it) / (epochs * iterations) * 0.2
                    val_fit = train_fit - 0.05
                    loss = 1.0 - train_fit
                    
                    # Log metrics
                    db.log_fitness(run_id, epoch, it, train_fit, val_fit, loss)
                    
                    # Update progress
                    progress.progress(((epoch-1) * iterations + it) / (epochs * iterations))
                    train_metric.metric("Train Fitness", f"{train_fit:.4f}")
                    val_metric.metric("Val Fitness", f"{val_fit:.4f}")
                    
                    # Update plot every few iterations
                    if it % 5 == 0:
                        fig = plot_fitness_history(db, run_id)
                        if fig:
                            plot_container.plotly_chart(fig)
            
            train_time = time.time() - start_time
            db.update_run(run_id, val_fit, epoch, train_time)
            
            st.success(f"Training completed! Best fitness: {val_fit:.4f}")
            
            # Show final plot
            fig = plot_fitness_history(db, run_id)
            if fig:
                st.plotly_chart(fig)
                
        except Exception as e:
            st.error(f"Training failed: {str(e)}")


if __name__ == "__main__":
    main()