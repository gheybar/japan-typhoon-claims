---
name: document-code
description: Add NumPy-style docstrings and valuable inline comments to a class, class method, or module-level function, following this project's established documentation conventions
---

# Document Code: Docstrings & Inline Comments

You are adding documentation (docstring + inline comments) to a specified class, class method, or module-level function. You must follow these established conventions exactly.

## Step 1: Determine the Target Type

Identify what the user is pointing you at:

| Target type | How to recognise |
|---|---|
| **Class** | `class Foo:` — lives in `calculators/`, `utils/`, etc. |
| **Class method** | `def bar(self, ...)` inside a class |
| **Module-level function** | `def baz(...)` at module level, typically in `orchestrators/` or `utils/` |

## Step 2: Read Context

Before writing anything:

1. **Read the target file** — understand the full code block you are documenting.
2. **Read the orchestrator(s)** that invoke the target (e.g., `pipeline/orchestrators/data_workflow.py`, `pipeline/run_cron.py`) — this tells you the *usage* context and what comes upstream/downstream.
3. **Read surrounding code in the same file** — match the existing commenting density and style exactly.

## Step 3: Write the Docstring

Use **NumPy-style** docstrings. The sections to include depend on the target type:

### Class Docstring

```
"""
High-level overview of what the class does and why it exists (1-3 sentences).

Parameters
----------
None
    This class requires no constructor arguments. All parameters are
    passed to the ``method_name`` method.

    — OR if the class does take constructor arguments —

param_name : type
    Description of the parameter.

Usage
-----
>>> instance = ClassName()
>>> result = instance.method(session, arg1, arg2)

Workflow
-------
1. First step the class performs (mention the external API, data source, etc.).
2. Second step (mention any filtering, reshaping, or transformation logic).
3. Third step (mention any fallback strategies or special handling).
...

Returns
-------
pd.DataFrame (or appropriate type)
    Description of what the primary method returns, including
    index/column structure for DataFrames.
"""
```

**Key rules for class docstrings:**
- The **Usage** section must show realistic invocations based on how the class is actually called in the orchestrator files — not hypothetical examples.
- The **Workflow** section describes the end-to-end process the class performs, not just individual method mechanics.
- If the class has a single primary method (`.fetch()`, `.build()`, `.calculate()`, `.convert()`), the Returns section describes that method's output.

### Class Method Docstring

```
"""
High-level overview of what the method does (1-2 sentences).

Parameters
----------
param1 : type
    Description, including units, format, or constraints.
param2 : type
    Description.

Returns
-------
type
    Description of the return value, including structure
    (e.g., index/column layout for DataFrames).
"""
```

**Key rules for class method docstrings:**
- Do NOT include Usage or Workflow sections — those belong on the class docstring.
- Do include enough context in the overview line to understand *why* the method exists, not just *what* it does mechanically.

### Module-Level Function Docstring

```
"""
High-level overview of the function (1-2 sentences).

Parameters
----------
param1 : type
    Description.
param2 : type
    Description.

Workflow
--------
1. Step description (mention which class/utility is invoked).
2. Step description.
...

Returns
-------
type
    Description of return value.
"""
```

**Key rules for module-level function docstrings:**
- Section order: overview → Parameters → Workflow → Returns.
- Orchestrator functions (including `main()` in entrypoint scripts like `run_cron.py`) MUST have a **Workflow** section because they coordinate multiple steps.
- Utility functions (e.g., in `date_utils.py`) should have Workflow only if multi-step; otherwise Parameters + Returns is sufficient.
- Even short helper functions must include **Parameters** and **Returns** sections — a one-line overview alone is insufficient.

## Step 4: Write Inline Comments

Add comments throughout the code block following these conventions:

### Comment Style Rules

1. **Explain *why*, not *what*** — unless the *what* involves non-obvious pandas/API mechanics.
   - Bad: `# Rename columns` (the code already says `.rename(columns=...)`)
   - Good: `# Rename to consistent column names used across the pipeline`

2. **Comment before logical blocks**, not on every line. A comment covers the next 1-3 lines of code that form a logical unit.

3. **Mention downstream/upstream implications** when relevant:
   - `# Forward-fill to propagate the latest known workout date forward until a new workout date is observed for each bond`
   - `# Strip pricing source tags so that BVAL and BGN DataFrames share the same column names for combine_first alignment`

4. **Explain vendor-specific or domain-specific reasoning**:
   - `# We use CMPL as the pricing source as BQL's native FX conversion uses this source as well`
   - `# Rationale is that WORKOUT_DATE via BQL only gives the workout date based on the bond's latest pricing when the script is executed, so may change over time`

5. **Use `# Initialise...` comments** before list/dict initialisations that accumulate results in a loop:
   - `# Initialise an empty list to contain all the asynchronously generated Promises`

6. **Use `# Step N:` comments** in orchestrator functions to match the Workflow docstring.

7. **Explain loop purpose** before `for` loops:
   - `# Run a for loop for each adjusted EOM date`

8. **Explain sort/dedup logic** with column-level detail when the operation is non-trivial:
   - `# Sort by (ID asc, AMT_OUT_DATE asc, AMT_OUT desc) so that within each (ID, AMT_OUT_DATE) group, non-NaN / larger amounts appear first`

9. **Method chain comments**: For multi-line pandas chains, place a comment above the chain explaining the overall intent, and use inline comments on individual steps only if their purpose isn't clear from context:
   ```python
   # Aggregate daily observations to monthly: sort by DATE so that groupby.last()
   # picks the chronologically last non-NaN value within each (EOM_DATE, ID) group,
   # then unstack bond IDs into columns to produce the wide-format panel
   pr_df = (pr_df.sort_values('DATE')
           .groupby(['EOM_DATE', 'ID'])[field]
           .last(skipna=True)
           .unstack('ID')
           # Reindex to ensure all calendar EOM dates are present, even those without data (will be NaN)
           .reindex(eom_dates))
   ```

10. **Match existing density** — read the surrounding code in the file and match how frequently comments appear. Don't over-comment simple assignments, but don't leave complex logic unexplained.

## Step 5: File Header Comment

Every Python file in this codebase starts with a comment indicating its module path:
```python
# pipeline/calculators/data_processor.py
```
If the target file is missing this, add it as line 1.

## Step 6: Apply the Edit

Use the **Edit tool** to replace the existing code block (docstring + body) with the documented version. Do NOT rewrite any logic — only add/modify docstrings and comments.

## Example: Fully Documented Class (for reference)

```python
class AmtOutFetcher:
    """
    Fetch amount outstanding history via pyrefdata, combine with AMT_ISSUED
    from the bond universe, deduplicate and clean.

    Parameters
    ----------
    None
        This class requires no constructor arguments. All parameters are
        passed to the ``fetch`` method.

    Usage
    -----
    >>> amt_fetcher = AmtOutFetcher()
    >>> amt_out_hist_df = amt_fetcher.fetch(session, bql_df)

    Workflow
    -------
    1. Extract the unique bond IDs and their AMT_ISSUED + ISSUE_DATE
       from the BQL universe DataFrame.
    2. Submit an async pyrefdata BDH request for AMT_OUTSTANDING
       across all bonds, from the earliest ISSUE_DATE to today.
    3. Reshape the response into long format (ID, AMT_OUT_DATE, AMT_OUT).
    4. Concatenate with AMT_ISSUED rows (using ISSUE_DATE as AMT_OUT_DATE)
       so every bond has at least one amount outstanding observation.
    5. Deduplicate on (ID, AMT_OUT_DATE), preferring non-NaN / larger
       amounts; replace zeros with NaN.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns [ID, AMT_OUT_DATE, AMT_OUT],
        sorted by (ID, AMT_OUT_DATE), ready for merge_asof in PanelBuilder.
    """
```
