# Hi, I'm Bowen (Victor) Cheng

I recently earned my M.S. in Applied Data Science at the University of Chicago. I'm looking for early-career roles in applied AI, machine learning, and data science.

I like building systems that people can check. Three questions have guided my recent work:

- **When should an agent ask for approval?** I built a text-to-SQL agent with AWS Strands Agents and MCP, experimented with human approval steps, and used mem0 to retain context across sessions.
- **Does retrieval make answers more trustworthy?** In a financial news project, our team compared Flan-T5 with and without retrieved articles. Answer faithfulness rose from 0.00 to 0.98 on our benchmark, an improvement that ROUGE-L missed.
- **When does a map need an update?** In a four-person UChicago capstone with HERE Technologies, we screened GPS traces from 1.9 million trips in Munich. Our pipeline avoided 86% of re-clustering runs while detecting 56% of verified closures and 75% of new lanes.

## Runnable examples

These are standalone, AI-assisted illustrations using synthetic data, separate from the original coursework. Clone this repository and run any command with Python 3.10+. No packages or credentials required.

| Question | Run | What to look for |
| --- | --- | --- |
| How can a SQL tool pause for review? | [`python demos/approval.py`](demos/approval.py) | A simulated approval flag gates a fixed SQLite query. No live LLM or production sandbox. |
| Can repeated words dominate search? | [`python demos/search.py`](demos/search.py) | BM25 ranks a headline matching both terms above one repeating a single term. |
| Does a spending gap imply coupon lift? | [`python demos/lift.py`](demos/lift.py) | A $64 gap disappears after accounting for purchase frequency in this constructed example. |

## Public projects

- [Pricing optimization](https://github.com/VictorCheng315/pricing-optimization-oj) — Estimate orange juice demand and explore how promotions affect pricing decisions.
- [Customer churn and lifetime value](https://github.com/VictorCheng315/customer-churn-ltv-analysis) — Use transaction histories to define churn and measure revenue concentration.
- [Austin animal shelter](https://github.com/VictorCheng315/austin-animal-shelter-analysis) — Explore intake and outcome records to understand shelter operations.

## Tools

Python, SQL, R, PySpark, PyTorch, scikit-learn, Hugging Face Transformers, Git

## Connect
- [LinkedIn](https://www.linkedin.com/in/bowen-cheng-175393244)
- Email: bowen.cheng315@hotmail.com
