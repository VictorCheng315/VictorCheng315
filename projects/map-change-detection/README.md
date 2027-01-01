# When should a lane map be refreshed?

**University of Chicago × HERE Technologies | Applied Data Science industry capstone | Group work**

Our team studied how to prioritize map updates when reprocessing every road segment is expensive. The central question was how much work a screening step can save while still catching important changes.

## How to evaluate a refresh decision

Consider a road that appears to have lost a lane. A temporary drop in traffic can look similar to a closure. Refreshing too often wastes computation, while waiting too long leaves the map out of date.

Three questions help distinguish these costs:

- **Work saved:** How often can the system skip a full refresh?
- **Precision:** Of the alerts sent for review, how many correspond to verified changes?
- **Recall:** Of the changes known to have happened, how many triggered an alert?

A useful comparison reports these measures together, separately for closures and additions. A system that never requests a refresh would save all the computation and miss every change.

This is a high-level portfolio overview of a collaborative project. Source code, partner materials, data and benchmark results are omitted.
