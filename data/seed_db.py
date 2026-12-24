import argparse
import random
import sqlite3
from datetime import date, timedelta

from src.config import DB_PATH

SEED = 42
START_ORDER_DATE = date(2025, 1, 1)
END_ORDER_DATE = date(2026, 11, 30)

# Mock static conversion rates: USD value of 1 unit of currency.
# Example: 1 GBP = 1.27 USD (so usd_amount / fx_rate_to_usd = GBP amount).
# Monetary columns stored in order_items and refunds are already in USD.
FX_RATES_TO_USD = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "INR": 0.012,
    "JPY": 0.0067,
}

COUNTRY_TO_REGION = {
    "USA": "NA",
    "Canada": "NA",
    "UK": "EMEA",
    "Germany": "EMEA",
    "France": "EMEA",
    "India": "APAC",
    "Japan": "APAC",
    "Australia": "APAC",
}

COUNTRY_DEFAULT_CURRENCY = {
    "USA": "USD",
    "Canada": "USD",
    "UK": "GBP",
    "Germany": "EUR",
    "France": "EUR",
    "India": "INR",
    "Japan": "JPY",
    "Australia": "USD",
}

FIRST_NAMES = [
    "Aarav", "Alice", "Priya", "Daniel", "Elena", "Marcus",
    "Hannah", "Kenji", "Sofia", "Liam", "Nadia", "Carlos",
]
LAST_NAMES = [
    "Sharma", "Smith", "Patel", "Johnson", "Muller",
    "Brown", "Tanaka", "Garcia", "Chen", "Wilson",
]

SALES_REPS = [
    (1, "Maya Lin", "NA", "2023-08-14", 420000.0),
    (2, "Jordan Brooks", "NA", "2024-02-05", 380000.0),
    (3, "Rachel Green", "NA", "2024-09-10", 310000.0),
    (4, "Owen Carter", "NA", "2025-03-01", 260000.0),
    (5, "Lucas Meyer", "EMEA", "2023-11-20", 390000.0),
    (6, "Claire Bennett", "EMEA", "2024-05-12", 340000.0),
    (7, "Amir Haddad", "EMEA", "2025-01-15", 280000.0),
    (8, "Ananya Iyer", "APAC", "2024-01-08", 350000.0),
    (9, "Haruto Sato", "APAC", "2024-07-22", 320000.0),
    (10, "Mei Zhou", "APAC", "2025-04-03", 250000.0),
]

# Last two products have is_active = 0 (discontinued) for realistic catalog queries.
PRODUCTS = [
    (101, "Cloud Compute Starter", "Infrastructure", "recurring", 150.00, 60.00, 1),
    (102, "Cloud Compute Enterprise", "Infrastructure", "recurring", 480.00, 190.00, 1),
    (103, "Managed Data Warehouse", "Infrastructure", "recurring", 350.00, 145.00, 1),
    (104, "Analytics Suite Core", "Software", "recurring", 120.00, 22.00, 1),
    (105, "Analytics Suite Pro", "Software", "recurring", 260.00, 48.00, 1),
    (106, "SQL Copilot Seat", "Software", "recurring", 45.00, 12.00, 1),
    (107, "Onboarding Implementation", "Services", "one_time", 900.00, 520.00, 1),
    (108, "Security Audit Pack", "Services", "one_time", 1200.00, 650.00, 1),
    (109, "Dedicated Support SLA", "Add-ons", "recurring", 200.00, 85.00, 1),
    (110, "SSO & Audit Log Add-on", "Add-ons", "recurring", 95.00, 18.00, 1),
    (111, "Legacy BI Connector", "Add-ons", "one_time", 140.00, 45.00, 0),
    (112, "On-Prem Sync Agent", "Software", "recurring", 180.00, 70.00, 0),
]

REFUND_REASONS = [
    "billing_error",
    "service_downtime",
    "customer_churn",
    "duplicate_charge",
    "scope_change",
]


## CHECK (...) && UNIQUE (order_id, product_id) - Database-level guardrails that reject bad values 
## (like an invalid status or duplicate product line on the same order) even if application code has a bug. 

## ISO date strings ("YYYY-MM-DD") — SQLite has no native DATE type, so storing dates in YYYY-MM-DD format 
## lets text comparisons (order_date >= signup_date) and ORDER BY sort chronologically.
SCHEMA_STATEMENTS = [
    """
    CREATE TABLE customers (
        customer_id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        signup_date TEXT NOT NULL,
        country TEXT NOT NULL,
        region TEXT NOT NULL CHECK (region IN ('NA', 'EMEA', 'APAC')),
        segment TEXT NOT NULL CHECK (segment IN ('Enterprise', 'SMB', 'Startup')),
        acquisition_channel TEXT NOT NULL CHECK (
            acquisition_channel IN ('organic', 'paid_search', 'partner', 'outbound')
        )
    )
    """,
    """
    CREATE TABLE sales_reps (
        rep_id INTEGER PRIMARY KEY,
        rep_name TEXT NOT NULL,
        region TEXT NOT NULL CHECK (region IN ('NA', 'EMEA', 'APAC')),
        hire_date TEXT NOT NULL,
        quota_usd REAL NOT NULL CHECK (quota_usd > 0)
    )
    """,
    """
    CREATE TABLE products (
        product_id INTEGER PRIMARY KEY,
        product_name TEXT NOT NULL,
        category TEXT NOT NULL CHECK (
            category IN ('Infrastructure', 'Software', 'Services', 'Add-ons')
        ),
        billing_type TEXT NOT NULL CHECK (billing_type IN ('recurring', 'one_time')),
        unit_price_usd REAL NOT NULL CHECK (unit_price_usd > 0),
        unit_cost_usd REAL NOT NULL CHECK (unit_cost_usd >= 0),
        is_active INTEGER NOT NULL CHECK (is_active IN (0, 1))
    )
    """,
    """
    CREATE TABLE orders (
        order_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL,
        rep_id INTEGER,
        order_date TEXT NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('completed', 'pending', 'cancelled', 'partially_refunded')
        ),
        currency TEXT NOT NULL CHECK (currency IN ('USD', 'GBP', 'EUR', 'INR', 'JPY')),
        fx_rate_to_usd REAL NOT NULL CHECK (fx_rate_to_usd > 0),
        discount_pct REAL NOT NULL CHECK (discount_pct >= 0.0 AND discount_pct <= 0.25),
        FOREIGN KEY (customer_id) REFERENCES customers (customer_id),
        FOREIGN KEY (rep_id) REFERENCES sales_reps (rep_id)
    )
    """,
    """
    CREATE TABLE order_items (
        order_item_id INTEGER PRIMARY KEY,
        order_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        quantity INTEGER NOT NULL CHECK (quantity > 0),
        unit_price_usd REAL NOT NULL CHECK (unit_price_usd > 0),
        line_discount_usd REAL NOT NULL CHECK (line_discount_usd >= 0),
        line_total_usd REAL NOT NULL CHECK (line_total_usd >= 0),
        FOREIGN KEY (order_id) REFERENCES orders (order_id),
        FOREIGN KEY (product_id) REFERENCES products (product_id),
        UNIQUE (order_id, product_id)
    )
    """,
    """
    CREATE TABLE refunds (
        refund_id INTEGER PRIMARY KEY,
        order_id INTEGER NOT NULL,
        refund_date TEXT NOT NULL,
        refund_amount_usd REAL NOT NULL CHECK (refund_amount_usd > 0),
        reason TEXT NOT NULL CHECK (
            reason IN (
                'billing_error',
                'service_downtime',
                'customer_churn',
                'duplicate_charge',
                'scope_change'
            )
        ),
        FOREIGN KEY (order_id) REFERENCES orders (order_id)
    )
    """,

    ## CREATE INDEX ... — Speeds up WHERE/JOIN lookups on order_date, customer_id, order_id, and refunds.order_id 
    ## without scanning whole tables.
    "CREATE INDEX idx_orders_order_date ON orders (order_date)",
    "CREATE INDEX idx_orders_customer_id ON orders (customer_id)",
    "CREATE INDEX idx_order_items_order_id ON order_items (order_id)",
    "CREATE INDEX idx_refunds_order_id ON refunds (order_id)",
]


def random_date(rng: random.Random, start: date, end: date) -> date:
    """Return a uniformly random date between start and end (inclusive)."""
    return start + timedelta(days=rng.randint(0, (end - start).days))


def create_schema(conn: sqlite3.Connection) -> None:
    for statement in SCHEMA_STATEMENTS:
        conn.execute(statement)


def seed_data(conn: sqlite3.Connection) -> dict[str, int]:
    rng = random.Random(SEED)

    # 1. Customers (60 rows, guaranteed unique names and RFC-2606 safe fake emails)
    name_pairs = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES]
    rng.shuffle(name_pairs)
    countries = list(COUNTRY_TO_REGION.keys())
    segments = ["Enterprise", "SMB", "Startup"]
    channels = ["organic", "paid_search", "partner", "outbound"]

    customers = []
    customer_meta = []
    for cid, (first, last) in enumerate(name_pairs[:60], start=1):
        country = rng.choice(countries)
        region = COUNTRY_TO_REGION[country]
        segment = rng.choices(segments, weights=[0.25, 0.45, 0.30])[0]
        channel = rng.choices(channels, weights=[0.30, 0.25, 0.20, 0.25])[0]
        signup_dt = random_date(rng, date(2024, 1, 1), date(2026, 6, 30))
        email = f"{first.lower()}.{last.lower()}@company{cid:02d}.example.com"

        customers.append((
            cid, f"{first} {last}", email, signup_dt.isoformat(),
            country, region, segment, channel,
        ))
        customer_meta.append({
            "customer_id": cid,
            "country": country,
            "region": region,
            "acquisition_channel": channel,
            "signup_date": signup_dt,
        })

    ## conn.executemany("INSERT ... VALUES (?, ?, ...)", rows) — Inserts batches faster than looping execute(), 
    ## and the ? placeholders handle quoting/escaping safely instead of string concatenation (which causes SQL injection bugs).
    conn.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        customers,
    )

    # 2. Sales reps (10 rows)
    conn.executemany("INSERT INTO sales_reps VALUES (?, ?, ?, ?, ?)", SALES_REPS)
    rep_meta = [
        {"rep_id": r[0], "region": r[2], "hire_date": date.fromisoformat(r[3])}
        for r in SALES_REPS
    ]

    # 3. Products (12 rows)
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", PRODUCTS)

    # 4. Orders (240 rows)
    statuses = ["completed", "pending", "cancelled", "partially_refunded"]
    discounts = [0.0, 0.0, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]

    orders = []
    order_meta = []
    for order_id in range(1001, 1241):
        cust = rng.choice(customer_meta)
        earliest_order_dt = max(START_ORDER_DATE, cust["signup_date"])
        order_dt = random_date(rng, earliest_order_dt, END_ORDER_DATE)

        # Self-serve organic orders can have rep_id = NULL.
        if cust["acquisition_channel"] == "organic" and rng.random() < 0.70:
            rep_id = None
        else:
            eligible_same_region = [
                r for r in rep_meta
                if r["region"] == cust["region"] and r["hire_date"] <= order_dt
            ]
            eligible_any = [r for r in rep_meta if r["hire_date"] <= order_dt]
            chosen_rep = rng.choice(eligible_same_region or eligible_any)
            rep_id = chosen_rep["rep_id"]

        currency = (
            COUNTRY_DEFAULT_CURRENCY[cust["country"]]
            if rng.random() < 0.75
            else "USD"
        )
        fx_rate = FX_RATES_TO_USD[currency]
        discount_pct = rng.choice(discounts)
        status = rng.choices(statuses, weights=[0.67, 0.12, 0.11, 0.10])[0]

        orders.append((
            order_id, cust["customer_id"], rep_id, order_dt.isoformat(),
            status, currency, fx_rate, discount_pct,
        ))
        order_meta.append({
            "order_id": order_id,
            "order_date": order_dt,
            "status": status,
            "discount_pct": discount_pct,
        })

    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        orders,
    )

    # 5. Order items (1-3 distinct products per order; expected ~420 rows)
    order_items = []
    order_totals: dict[int, float] = {}
    next_item_id = 1

    for order in order_meta:
        num_items = rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20])[0]
        for prod in rng.sample(PRODUCTS, k=num_items):
            prod_id, _, _, billing_type, unit_price_usd, _, _ = prod
            qty = rng.randint(1, 2) if billing_type == "one_time" else rng.randint(1, 6)
            gross = qty * unit_price_usd
            line_discount = round(gross * order["discount_pct"], 2)
            line_total = round(gross - line_discount, 2)

            order_items.append((
                next_item_id, order["order_id"], prod_id, qty,
                unit_price_usd, line_discount, line_total,
            ))
            order_totals[order["order_id"]] = round(
                order_totals.get(order["order_id"], 0.0) + line_total,
                2,
            )
            next_item_id += 1

    conn.executemany(
        "INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?, ?)",
        order_items,
    )

    # 6. Refunds (~35 rows): every partially_refunded order gets 1 partial refund,
    # plus a handful of completed orders get billing-error/churn/full refunds.
    partial_orders = [o for o in order_meta if o["status"] == "partially_refunded"]
    completed_orders = [o for o in order_meta if o["status"] == "completed"]
    extra_needed = max(0, 35 - len(partial_orders))
    refunded_completed = rng.sample(
        completed_orders,
        k=min(extra_needed, len(completed_orders)),
    )

    refunds = []
    next_refund_id = 1
    for order in partial_orders:
        total = order_totals[order["order_id"]]
        amount = round(total * round(rng.uniform(0.15, 0.65), 2), 2)
        latest_refund_dt = min(END_ORDER_DATE, order["order_date"] + timedelta(days=45))
        refund_dt = random_date(rng, order["order_date"], latest_refund_dt)
        refunds.append((
            next_refund_id, order["order_id"], refund_dt.isoformat(),
            amount, rng.choice(REFUND_REASONS),
        ))
        next_refund_id += 1

    for order in refunded_completed:
        total = order_totals[order["order_id"]]
        ratio = rng.choice([0.10, 0.20, 0.25, 0.50, 1.0])
        amount = round(min(total, total * ratio), 2)
        latest_refund_dt = min(END_ORDER_DATE, order["order_date"] + timedelta(days=45))
        refund_dt = random_date(rng, order["order_date"], latest_refund_dt)
        refunds.append((
            next_refund_id, order["order_id"], refund_dt.isoformat(),
            amount, rng.choice(REFUND_REASONS),
        ))
        next_refund_id += 1

    conn.executemany("INSERT INTO refunds VALUES (?, ?, ?, ?, ?)", refunds)

    return {
        "customers": len(customers),
        "sales_reps": len(SALES_REPS),
        "products": len(PRODUCTS),
        "orders": len(orders),
        "order_items": len(order_items),
        "refunds": len(refunds),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed the deterministic B2B SaaS analytics SQLite database."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing database file (if present) and rebuild from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        if not args.reset:
            print(f"Database already exists at {DB_PATH}. Use --reset to rebuild it.")
            return
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        ## SQLite ignores FOREIGN KEY constraints by default and does not save that flag in 
        ## the .db file, so any script writing to it has to turn it on per connection.
        conn.execute("PRAGMA foreign_keys = ON;")
        create_schema(conn)
        counts = seed_data(conn)

        ## conn.commit() — Changes aren't finalized on disk until commit()
        conn.commit()
    finally:
        ## finally releases the Windows file lock even if an error happens midway.
        conn.close()

    total = sum(counts.values())
    print(f"Seeded {DB_PATH} ({total} total rows):")
    for table, count in counts.items():
        print(f"  {table}: {count}")



## if __name__ == "__main__": — Ensures main() only runs when executed as a script (python -m data.seed_db), 
## not if another module or test imports something from it.
if __name__ == "__main__":
    main()