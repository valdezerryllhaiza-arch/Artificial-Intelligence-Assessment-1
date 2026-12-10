# Import libraries needed for data handling, calculations, and graphs
from itertools import product
from pathlib import Path
import pandas as pd

# Import tools for evaluating the rule sets
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

# Import matplotlib for creating graphs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Set the random seed to keep the result consistent across runs, define the test size, and set up paths for output and data files
SEED = 42

# Set the test size to 30% of the dataset
TEST_SIZE = 0.30

# Set locations for the output folder and dataset
OUTPUT_DIR = Path(__file__).resolve().parent / "results_compare"
DATA_FILE = Path(__file__).resolve().parent / "car_evaluation.csv"

# Indicate whether the rules sets are my own or not. 
RULES_ARE_MY_OWN = False 

# Define the dataset columns, car classes, and possible values for each attributes. 
COLS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
ATTRS = COLS[:-1]
LABELS = ["unacc", "acc", "good", "vgood"]

# List the possisble values for each car attribute.
VALUES = {
    "buying": ["vhigh", "high", "med", "low"],
    "maint": ["vhigh", "high", "med", "low"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"],
}

def rule(name, predicted_class, reason, **conditions):
    # Check if the predicted class is valid
    if predicted_class not in LABELS:
        raise ValueError(f"{name}: unknown class {predicted_class!r}")
    
    # Store and check the conditions of the rule
    cleaned = {}
    for attribute, allowed in conditions.items():
        if attribute not in VALUES:
            raise ValueError(f"{name}: unknown attribute {attribute!r}")
        
        allowed = [allowed] if isinstance(allowed, str) else list(allowed)
        
        # MAke sure each condition is valid values
        for value in allowed:
            if value not in VALUES[attribute]:
                raise ValueError(f"{name}: {value!r} is not a value of {attribute}")
        
        cleaned[attribute] = set(allowed)

    # Return the completed rule with its name, reason, and conditions
    return {"name": name, "class": predicted_class, "reason": reason,
            "conditions": cleaned}

#Define the compact rule set using fewer rules and dconditions
COMPACT_RULES = [
    rule("C1", "unacc", "Unsafe cars are automatically rejected", safety="low"),
    rule("C2", "unacc", "A regular buyer prefers 4 or more seats", persons="2"),
    rule("C3", "unacc", "Very high price and very high maintenance", buying="vhigh", maint="vhigh"),
    rule("C4", "acc", "A safe car is acceptable", safety=["med", "high"]),
]

# Set the default class when no rule matches for the compact rule set
COMPACT_DEFAULT = "unacc" 

# Define the detailed rule set with more specific conditions
DETAILED_RULES = [
    # Rejections come first so that no later rule can overrule them
    rule("D1", "unacc", "Unsafe cars are automatically rejected", safety="low"),
    rule("D2", "unacc", "A regular buyer prefers 4 or more seats", persons="2"),
    rule("D3", "unacc", "Very high price and very high maintenance look like a luxury car",
         buying="vhigh", maint="vhigh"),

    # Top classes next, from the strictest to the least strict
    rule("D4", "vgood", "High safety, low costs, 3+ doors, many seats and a big boot",
         safety="high", buying=["low", "med"], maint="low",
         doors=["3", "4", "5more"], persons="more", lug_boot="big"),
    rule("D5", "good", "As vgood but without the big boot requirement",
         safety="high", buying=["low", "med"], maint="low",
         doors=["3", "4", "5more"], persons="more"),
    rule("D6", "good", "As vgood but 4 seats are enough, with a big boot",
         safety="high", buying=["low", "med"], maint="low",
         doors=["3", "4", "5more"], lug_boot="big"),

    # Acceptable cars
    rule("D7", "acc", "High safety can make up for a poor price", safety="high"),
    rule("D8", "acc", "Medium safety is acceptable when price and maintenance are reasonable",
         safety="med", buying=["low", "med", "high"], maint=["low", "med", "high"]),
    rule("D9", "acc", "One very high cost can be compromised by a lower buying price",
         safety="med", maint="vhigh", buying=["low", "med"]),
    rule("D10", "acc", "One very high cost can be compromised by a lower maintenance cost",
         safety="med", buying="vhigh", maint=["low", "med"]),
]

# Set the default class for the detailed rule set
DETAILED_DEFAULT = "unacc"  

# Store both rule set and their default classes for easy comparison
RULE_SETS = {
    "Compact rules": (COMPACT_RULES, COMPACT_DEFAULT),
    "Detailed rules": (DETAILED_RULES, DETAILED_DEFAULT),
}

#assign colors to each model for consistent visualization in graphs
COLOURS = {"Majority baseline": "#9aa0a6", "Compact rules": "#1f77b4",
           "Detailed rules": "#e07b00"}


def load_dataset(path):
    # Read the CSV file
    df = pd.read_csv(path, header=None, dtype=str, skipinitialspace=True)

    #Remove empty rows
    df = df.dropna(how="all")

    #Check if the dataset has exactly seven columns
    if df.shape[1] != 7:
        raise ValueError("The CSV must have 7 columns")

    # Assign column names and clean text values
    df.columns = COLS
    df = df.apply(lambda column: column.str.strip().str.lower())

    # Remove header row if the CSV already contains one
    if df.iloc[0]["buying"] == "buying":
        df = df.iloc[1:]

    df = df.reset_index(drop=True)

    # Check that all car attributes contain valid values
    for attribute in ATTRS:
        bad = set(df[attribute]) - set(VALUES[attribute])
        if bad:
            raise ValueError(f"Unexpected values in {attribute}: {bad}")

    # Check that all class labels are valid
    bad = set(df["class"]) - set(LABELS)
    if bad:
        raise ValueError(f"Unexpected class labels: {bad}")
    return df

def rule_matches(one_rule, car):
    # Check the rules in order and use the first matching rule
    return all(car[attribute] in allowed
               for attribute, allowed in one_rule["conditions"].items())

def classify(rules, default, car):
    # Check the rules in order and use the first matching rules
    for one_rule in rules:
        if rule_matches(one_rule, car):
            return one_rule["class"], one_rule["name"]

    # Return the default class if no rule matches
    return default, "default"


def predict_table(rules, default, df):
    # Convert the dataset into a list of car records
    cars = df[ATTRS].to_dict("records")

    #Classify each car using the selected rules
    results = [classify(rules, default, car) for car in cars]

    #Return the predicted classes and the rules used
    return [r[0] for r in results], [r[1] for r in results]


def explain(rules, default, car):
    # Find the predicted class and the rule responsible
    predicted, name = classify(rules, default, car)

    # Explain when the default class is used
    if name == "default":
        return f"{predicted} (no rule matched, default class)"

    # Find the rule that classified the car
    one_rule = next(r for r in rules if r["name"] == name)

    # Display the conditions and reason behind the prediction
    conditions = " AND ".join(f"{a} in {sorted(v)}" for a, v in one_rule["conditions"].items())

    return f"{predicted}  [{name}: IF {conditions}]  because: {one_rule['reason']}"



def validate_rules(set_name, rules, default):
    # Check whether rule names are unique
    names = [r["name"] for r in rules]
    if len(names) != len(set(names)):
        print(f"WARNING: {set_name} has duplicate rule names")

    # Initialize counters for unmatched and overlapping rules
    reach_default, overlaps, conflicts = 0, 0, []

    # Generate every possible combination of car attributes
    for combo in product(*(VALUES[a] for a in ATTRS)):
        car = dict(zip(ATTRS, combo))

        # Find all rules that match the current car
        matched = [r for r in rules if rule_matches(r, car)]

        # Count cars that do not match any rule
        if not matched:
            reach_default += 1

        # Count cars that match more than one rule
        elif len(matched) > 1:
            overlaps += 1

            # Check if the overlapping rules predict different classes
            if len({r["class"] for r in matched}) > 1:
                conflicts.append((combo, [(r["name"], r["class"]) for r in matched]))

    # Display the validation results
    print(f"  {set_name}: {len(rules)} rules; cars reaching the default class: "
          f"{reach_default}; cars matching 2+ rules: {overlaps} "
          f"(of which with different classes: {len(conflicts)})")
    
    for combo, matched in conflicts[:3]:
        print(f"      e.g. {combo} -> {matched}  (first match wins)")

    # Return the validation information
    return {"model": set_name, "rules": len(rules),
            "reach_default": reach_default, "overlaps": overlaps,
            "conflicting_overlaps": len(conflicts)}

def evaluate(model, y_true, y_pred):
    # Calculate precision, recall, and F1 score
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0)

    # Calculate the overall performance metrics
    metrics = {"model": model,
               "accuracy": accuracy_score(y_true, y_pred),
               "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
               "macro_precision": precision, "macro_recall": recall,
               "macro_f1": f1}

    # Create a confusion matrix to compare actual and predicted classes
    matrix = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=LABELS),
                          index=[f"actual_{c}" for c in LABELS],
                          columns=[f"predicted_{c}" for c in LABELS])

    # Calculate performance scores for each individual class
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    
    per_class = pd.DataFrame({"class": LABELS, "precision": p, "recall": r, "f1_score": f, "support": s})
    
    return metrics, matrix, per_class


def complexity(rules):
    # Count the total number of rules and conditions
    total = sum(len(r["conditions"]) for r in rules)

    # Return the complexity information
    return {"number_of_rules": len(rules), "total_conditions": total,
            "mean_conditions_per_rule": total / len(rules) if rules else 0}

# Create a bar chart comparing the performance metrics
def figure_metrics(metrics_table, path):
    keys = [("accuracy", "Accuracy"), ("macro_precision", "Macro precision"),
            ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1")]
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.26
    for i, row in metrics_table.iterrows():
        xs = [j + (i - 1) * width for j in range(len(keys))]
        bars = ax.bar(xs, [row[k] for k, _ in keys], width,
                      label=row["model"], color=COLOURS[row["model"]])
        for bar, (k, _) in zip(bars, keys):
            ax.annotate(f"{row[k]:.3f}", (bar.get_x() + bar.get_width() / 2, 0.02),
                        ha="center", fontsize=8, color="white", rotation=90, va="bottom")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([n for _, n in keys])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(f"Predictive performance on the test set (30%, seed {SEED})")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

# Create confusion matrix graphs for the rule sets
def figure_confusion(matrices, path):
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 4.5))
    for ax, (name, matrix) in zip(axes, matrices.items()):
        values = matrix.values
        ax.imshow(values, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_xticklabels(LABELS)
        ax.set_yticks(range(4)); ax.set_yticklabels(LABELS)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
        ax.set_title(name)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, values[i, j], ha="center", va="center",
                        color="white" if values[i, j] > values.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

# Create graphs comparing precision, recall, and F1 scores for each class
def figure_per_class(per_class_tables, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    names = list(per_class_tables)
    for ax, (column, title) in zip(axes, [("precision", "Precision"),
                                          ("recall", "Recall"),
                                          ("f1_score", "F1 score")]):
        for i, name in enumerate(names):
            bars = ax.bar([j + (i - 0.5) * 0.38 for j in range(4)],
                          per_class_tables[name][column], 0.38,
                          label=name, color=COLOURS[name])
            for bar in bars:
                ax.annotate(f"{bar.get_height():.2f}",
                            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=7)
        ax.set_xticks(range(4)); ax.set_xticklabels(LABELS)
        ax.set_title(title); ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f"Per-class results on the test set (seed {SEED})")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(path, dpi=300); plt.close(fig)

# Create graphs comparing the complexity of the rule sets
def figure_complexity(complexity_table, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (column, title) in zip(axes, [("number_of_rules", "Number of rules"),
                                          ("total_conditions", "Total conditions"),
                                          ("mean_conditions_per_rule", "Conditions per rule")]):
        values = complexity_table[column].tolist()
        bars = ax.bar(complexity_table["model"], values, 0.5,
                      color=[COLOURS[m] for m in complexity_table["model"]])
        for bar in bars:
            text = f"{bar.get_height():.2f}" if column == "mean_conditions_per_rule" \
                else f"{bar.get_height():.0f}"
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(title); ax.set_ylim(0, max(values) * 1.18)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Rule complexity")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)



def main():
    if not RULES_ARE_MY_OWN:
        print("*" * 70)
        print("WARNING: RULES_ARE_MY_OWN is False. Replace the example rules with")
        print("your own two rule sets, then set RULES_ARE_MY_OWN = True.")
        print("*" * 70)

    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_dataset(DATA_FILE)
    train, test = train_test_split(data, test_size=TEST_SIZE, random_state=SEED,
                                   stratify=data["class"])
    print(f"Loaded {len(data)} cars; test set = {len(test)} cars (seed {SEED}).")

    print("\nRule checks over all 1,728 possible cars:")
    validation = [validate_rules(n, r, d) for n, (r, d) in RULE_SETS.items()]
    pd.DataFrame(validation).to_csv(OUTPUT_DIR / "rule_validation.csv", index=False)

    majority = train["class"].mode()[0]
    evaluations = {"Test set (30%)": test, "All 1,728 cars": data}
    metrics_by_eval, matrices, per_class = {}, {}, {}
    prediction_table = test[ATTRS + ["class"]].rename(columns={"class": "actual_class"})

    for eval_name, frame in evaluations.items():
        rows = [evaluate("Majority baseline", frame["class"],
                         [majority] * len(frame))[0]]
        for set_name, (rules, default) in RULE_SETS.items():
            predicted, rule_names = predict_table(rules, default, frame)
            metrics, matrix, per = evaluate(set_name, frame["class"], predicted)
            rows.append(metrics)
            if eval_name.startswith("Test"):
                matrices[set_name], per_class[set_name] = matrix, per
                prediction_table[set_name] = predicted
                prediction_table[set_name + " rule"] = rule_names
                matrix.to_csv(OUTPUT_DIR / f"confusion_{set_name.split()[0].lower()}_test.csv")
                per.to_csv(OUTPUT_DIR / f"per_class_{set_name.split()[0].lower()}_test.csv", index=False)
        metrics_by_eval[eval_name] = pd.DataFrame(rows)

    complexity_table = pd.DataFrame(
        [{"model": n, **complexity(r)} for n, (r, d) in RULE_SETS.items()])

    for eval_name, table in metrics_by_eval.items():
        print(f"\n=== {eval_name} ===")
        print(table.round(3).to_string(index=False))
        file_name = "metrics_test.csv" if eval_name.startswith("Test") else "metrics_all_cars.csv"
        table.to_csv(OUTPUT_DIR / file_name, index=False)
    print("\n=== Rule complexity ===")
    print(complexity_table.round(2).to_string(index=False))
    complexity_table.to_csv(OUTPUT_DIR / "complexity.csv", index=False)
    prediction_table.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    print("\nExample explanation (first test car):")
    car = test[ATTRS].iloc[0].to_dict()
    print("  Car:", car, "| actual:", test['class'].iloc[0])
    for set_name, (rules, default) in RULE_SETS.items():
        print(f"  {set_name}: {explain(rules, default, car)}")

    figure_metrics(metrics_by_eval["Test set (30%)"], OUTPUT_DIR / "figure1_metrics.png")
    figure_confusion(matrices, OUTPUT_DIR / "figure2_confusion_matrices.png")
    figure_per_class(per_class, OUTPUT_DIR / "figure3_per_class.png")
    figure_complexity(complexity_table, OUTPUT_DIR / "figure4_rule_complexity.png")
    print(f"\nAll results and figures saved in: {OUTPUT_DIR}")

# Run the main function when the file is executed
if __name__ == "__main__":
    main()