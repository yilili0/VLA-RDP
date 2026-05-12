import pandas as pd
df = pd.read_parquet('/mnt/data/yili/data/lerobot/unt/Fold/data/chunk-000/file-000.parquet')
print(df.columns.tolist())