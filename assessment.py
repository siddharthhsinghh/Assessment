import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# =========================================================
# CONFIG
# =========================================================
AMOUNT_TOLERANCE = 0.01
DELAY_THRESHOLD_DAYS = 2

# =========================================================
# DATA GENERATION
# =========================================================
def generate_sample_data():
    np.random.seed(42)
    base_date = datetime(2024, 1, 28)

    transactions = []
    settlements = []

    for i in range(1, 11):
        txn_id = f"T{i:03}"
        amount = round(np.random.uniform(100, 500), 2)
        txn_date = base_date + timedelta(days=i)

        transactions.append({
            "transaction_id": txn_id,
            "amount": amount,
            "txn_date": txn_date,
            "type": "payment"
        })

        # Default settlement
        settle_date = txn_date + timedelta(days=1)
        settle_amount = amount

        # --- Inject anomalies ---
        if i == 3:
            continue  # Missing settlement

        if i == 4:
            settle_date = txn_date + timedelta(days=5)  # delayed

        if i == 5:
            settle_amount = amount + 0.02  # rounding diff

        if i == 7:
            settle_date = datetime(2024, 2, 2)  # cross-month

        settlements.append({
            "transaction_id": txn_id,
            "amount": settle_amount,
            "settle_date": settle_date,
            "type": "payment"
        })

        if i == 6:
            # duplicate settlement
            settlements.append({
                "transaction_id": txn_id,
                "amount": settle_amount,
                "settle_date": settle_date,
                "type": "payment"
            })

    # Refund without original transaction
    settlements.append({
        "transaction_id": "R999",
        "amount": -200,
        "settle_date": datetime(2024, 1, 30),
        "type": "refund"
    })

    return pd.DataFrame(transactions), pd.DataFrame(settlements)

# =========================================================
# RECONCILIATION ENGINE
# =========================================================
class ReconciliationEngine:

    def __init__(self, transactions, settlements):
        self.txn = transactions
        self.settle = settlements
        self.report = {}

    def detect_duplicates(self):
        self.report["duplicates_settlements"] = self.settle[
            self.settle.duplicated(subset=["transaction_id"], keep=False)
        ]

    def merge_data(self):
        self.merged = pd.merge(
            self.txn,
            self.settle,
            on="transaction_id",
            how="outer",
            suffixes=("_txn", "_settle"),
            indicator=True
        )

    def detect_missing(self):
        self.report["missing_settlements"] = self.merged[
            self.merged["_merge"] == "left_only"
        ]

        self.report["missing_transactions"] = self.merged[
            self.merged["_merge"] == "right_only"
        ]

    def detect_amount_mismatch(self):
        matched = self.merged[self.merged["_merge"] == "both"]

        self.report["amount_mismatch"] = matched[
            abs(matched["amount_txn"] - matched["amount_settle"]) > AMOUNT_TOLERANCE
        ]

    def detect_delays(self):
        matched = self.merged[self.merged["_merge"] == "both"].copy()

        matched["delay_days"] = (matched["settle_date"] - matched["txn_date"]).dt.days

        self.report["delayed"] = matched[
            (matched["delay_days"] > DELAY_THRESHOLD_DAYS) |
            (matched["txn_date"].dt.month != matched["settle_date"].dt.month)
        ]

    def detect_refunds(self):
        self.report["refund_without_txn"] = self.settle[
            (self.settle["type"] == "refund") &
            (~self.settle["transaction_id"].isin(self.txn["transaction_id"]))
        ]

    def detect_rounding_aggregate(self):
        total_txn = self.txn["amount"].sum()
        total_settle = self.settle["amount"].sum()

        if abs(total_txn - total_settle) > AMOUNT_TOLERANCE:
            self.report["rounding_summary"] = {
                "total_txn": total_txn,
                "total_settle": total_settle,
                "difference": total_settle - total_txn
            }

    def run(self):
        self.detect_duplicates()
        self.merge_data()
        self.detect_missing()
        self.detect_amount_mismatch()
        self.detect_delays()
        self.detect_refunds()
        self.detect_rounding_aggregate()

        return self.report

# =========================================================
# REPORTING
# =========================================================
def print_report(report):
    print("\n========== RECONCILIATION REPORT ==========")

    for key, value in report.items():
        print(f"\n--- {key.upper()} ---")

        if isinstance(value, pd.DataFrame):
            if value.empty:
                print("No issues found")
            else:
                print(value)
        else:
            print(value)

# =========================================================
# MAIN EXECUTION
# =========================================================
if __name__ == "__main__":
    txn_df, settle_df = generate_sample_data()

    engine = ReconciliationEngine(txn_df, settle_df)
    report = engine.run()

    print_report(report)

def test_perfect_match():
    txn = pd.DataFrame({
        "transaction_id": ["T1"],
        "amount": [100],
        "txn_date": [datetime(2024,1,1)],
        "type": ["payment"]
    })

    settle = pd.DataFrame({
        "transaction_id": ["T1"],
        "amount": [100],
        "settle_date": [datetime(2024,1,2)],
        "type": ["payment"]
    })

    report = ReconciliationEngine(txn, settle).run()
    assert report["missing_settlements"].empty


def test_missing_settlement():
    txn, settle = generate_sample_data()
    report = ReconciliationEngine(txn, settle).run()
    assert not report["missing_settlements"].empty


def test_duplicate():
    txn, settle = generate_sample_data()
    report = ReconciliationEngine(txn, settle).run()
    assert not report["duplicates_settlements"].empty


def test_rounding_issue():
    txn, settle = generate_sample_data()
    report = ReconciliationEngine(txn, settle).run()
    assert "rounding_summary" in report


def test_refund():
    txn, settle = generate_sample_data()
    report = ReconciliationEngine(txn, settle).run()
    assert not report["refund_without_txn"].empty


def test_empty_data():
    txn = pd.DataFrame(columns=["transaction_id", "amount", "txn_date", "type"])
    settle = pd.DataFrame(columns=["transaction_id", "amount", "settle_date", "type"])

    report = ReconciliationEngine(txn, settle).run()
    assert report is not None


def test_large_data():
    txn, settle = generate_sample_data()

    txn = pd.concat([txn]*1000, ignore_index=True)
    settle = pd.concat([settle]*1000, ignore_index=True)

    report = ReconciliationEngine(txn, settle).run()
    assert report is not None