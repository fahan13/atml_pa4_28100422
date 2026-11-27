Course data repository (not committed). Clone it here and prepare the locked files:

```
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets data/atml-pa4-datasets
cd data/atml-pa4-datasets
python scripts/setup_data.py --all
```

The resolved upstream revisions are copied to `results/data/local_source_revisions.json`.
Set `PA4_DATA` to point at another prepared copy (for example a Kaggle input).
