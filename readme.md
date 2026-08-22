# Dynamic Multi-Period Fuzzy Portfolio Optimization

## Overview
This project presents an AI-driven, goal-oriented wealth management system that enhances the classical Markowitz Mean-Variance Optimization (MVO) model. It addresses the limitations of deterministic models by integrating a **Mamdani Fuzzy Inference System**, **FinBERT NLP Sentiment Analysis**, and a **Goal-Based Lifespan Milestone Engine** to adapt to uncertain market conditions dynamically. 

## Key Features
* **Baseline Markowitz Optimization**: Computes the traditional efficient frontier, Minimum Variance, and Maximum Sharpe portfolios[cite: 6].
* **Fuzzy Logic Shield**: Uses a 19-rule Mamdani fuzzy inference system to adjust asset allocation based on expected returns, risk levels, and specific investor profiles (Conservative, Moderate, Aggressive)[cite: 6, 7].
* **FinBERT Sentiment Integration**: Extracts real-time sentiment polarity scores ($S \in [-1, 1]$) from unstructured financial news to adjust expected returns[cite: 2, 7].
* **Lifespan Milestone Engine**: Dynamically increases risk aversion ($\gamma$) to transition from growth to capital-preservation assets as a specific financial goal horizon approaches[cite: 2, 6].
* **DRL Execution Filters**: Enforces real-world trading constraints, such as minimum lot sizes and maximum portfolio cardinality[cite: 2, 6].

## Repository Structure
The pipeline is divided into sequentially dependent Jupyter notebooks and Python scripts[cite: 6]:

* **`member1_data_engineering.ipynb`**: Downloads NSE historical price data, computes annualized statistics/covariance, and solves the classical Markowitz efficient frontier[cite: 2, 6].
* **`member2_fuzzy_logic.ipynb`**: Implements the Mamdani fuzzy inference system to generate fuzzy asset weights across different investor profiles[cite: 2].
* **`llm_integration.py`**: Integrates the HuggingFace `transformers` library (`ProsusAI/finbert`) for real-time news sentiment extraction[cite: 2, 7].
* **`milestone_engine.py`**: Calculates time-horizon risk penalties based on lifespan goals[cite: 2].
* **`drl_execution.py`**: Applies realistic execution filters to the theoretical portfolio weights[cite: 2].
* **`member3_integration.ipynb`**: Aggregates all model outputs to conduct side-by-side performance benchmarks (Return, Risk, Sharpe Ratio)[cite: 2].
* **`dashboard.py`**: An interactive 5-tab Streamlit application unifying the mathematical models, fuzzy inference surfaces, and performance metrics for end-users[cite: 2, 7].
* **`proposal_pipeline.py`**: Handles auxiliary proposal and data orchestration tasks.

## Installation
1. Clone this repository to your local machine.
2. Ensure you have Python 3.11+ installed[cite: 7].
3. Install the required dependencies using pip:
   ```bash
   pip install -r requirements.txt