import random
import csv
from datetime import datetime, timedelta

# Configuration
TOTAL_ROWS = 100000
FRAUD_ROWS = 1000
NORMAL_ROWS = 99000
OUTPUT_FILE = r'd:\git\fraud-detection\transactions_100k.csv'

HEADER = [
    "tx_num", "sndr_acct", "rcvr_acct", "date", "amt_usd", "is_tangible", 
    "tx_type", "time_of_day", "sender_ip_country", "receiver_ip_country", 
    "device_id", "device_fingerprint_anomaly", "velocity_24h", 
    "distance_from_home_ip", "is_weekend", "avg_tx_amt_30d", 
    "failed_login_attempts_prior", "account_age_days", "beneficiary_is_new", 
    "tx_currency", "mcc_risk_score", "is_fraud"
]

def generate_random_date():
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2025, 12, 31)
    days_between = (end_date - start_date).days
    random_days = random.randrange(days_between)
    return (start_date + timedelta(days=random_days)).strftime("%Y-%m-%d")

def generate_random_time():
    hour = random.randint(0, 23)
    minute = random.randint(0, 59)
    return f"{hour:02d}:{minute:02d}"

def generate_row(i, is_fraud):
    tx_num = f"TXN{100000 + i}"
    sndr_acct = f"ACC_{random.randint(10000, 99999)}"
    rcvr_acct = f"ACC_{random.randint(10000, 99999)}"
    date = generate_random_date()
    
    # Common fields
    tx_type = random.choice(["Card", "ACH", "Wire"])
    time_of_day = generate_random_time()
    sender_ip_country = "US"
    receiver_ip_country = "US"
    device_id = f"DEV_{random.randint(1000, 9999)}"
    is_weekend = random.choice(["TRUE", "FALSE"])
    tx_currency = "USD"
    
    if is_fraud:
        # Fraud Pattern (Obvious)
        amt_usd = round(random.uniform(500.0, 5000.0), 2) # Often higher
        is_tangible = "FALSE"
        device_fingerprint_anomaly = "TRUE"
        velocity_24h = random.randint(10, 50)
        distance_from_home_ip = random.randint(500, 10000)
        avg_tx_amt_30d = round(random.uniform(10.0, 100.0), 2) # Low history
        failed_login_attempts_prior = random.randint(3, 10)
        account_age_days = random.randint(1, 30) # New account
        beneficiary_is_new = "TRUE"
        mcc_risk_score = random.randint(4, 5)
        check_fraud = "TRUE"
    else:
        # Normal Pattern
        amt_usd = round(random.uniform(5.0, 500.0), 2)
        is_tangible = random.choice(["TRUE", "FALSE"])
        device_fingerprint_anomaly = "FALSE"
        velocity_24h = random.randint(0, 5)
        distance_from_home_ip = random.randint(0, 100)
        avg_tx_amt_30d = round(amt_usd * random.uniform(0.8, 1.2), 2)
        failed_login_attempts_prior = random.randint(0, 1)
        account_age_days = random.randint(30, 3000)
        beneficiary_is_new = random.choice(["TRUE", "FALSE"])
        mcc_risk_score = random.randint(1, 3)
        check_fraud = "FALSE"

    return [
        tx_num, sndr_acct, rcvr_acct, date, amt_usd, is_tangible, tx_type, 
        time_of_day, sender_ip_country, receiver_ip_country, device_id, 
        device_fingerprint_anomaly, velocity_24h, distance_from_home_ip, 
        is_weekend, avg_tx_amt_30d, failed_login_attempts_prior, 
        account_age_days, beneficiary_is_new, tx_currency, mcc_risk_score, 
        check_fraud
    ]

def main():
    print(f"Generating {TOTAL_ROWS} transactions...")
    
    # We will generate rows and write them.
    # To ensure random distribution of fraud, we can't just write 1000 fraud then 99000 normal.
    # We'll create a list of boolean flags (Fraud/Not Fraud) and shuffle it.
    
    flags = [True] * FRAUD_ROWS + [False] * NORMAL_ROWS
    random.shuffle(flags)
    
    with open(OUTPUT_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        
        for i, is_fraud in enumerate(flags):
            row = generate_row(i, is_fraud)
            writer.writerow(row)
            
            if (i+1) % 10000 == 0:
                print(f"Generated {i+1} rows...")
                
    print(f"Done. Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
