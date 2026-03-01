import pandas as pd

# ---------------- SMS ----------------
sms_df = pd.read_csv("SMS Spam.txt", sep="\t", header=None)
sms_df.columns = ["label", "message"]
sms_df.to_excel("spam_dataset.xlsx", index=False)


print("Converted successfully!")