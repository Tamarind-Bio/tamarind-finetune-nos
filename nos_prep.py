"""Input preparation for NOS finetuning.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
  run_scripts/preprocess_nos.py        parse_fasta .. process_dataframe_with_alignment and the split (copied unchanged,
                                       the `__main__` block became prepare_training_set)
  get_inputs.py `nos` (:21399-21428)   column and numeric-label checks (check_input_table)
  utils.py `require_numeric_target` (:2058-2079)
Needs ANARCI (the conda env in the image provides it).
"""

from __future__ import annotations

import os

import pandas as pd

ALLOWED_SPECIES = ["rabbit", "rat", "mouse", "human", "rhesus", "camel"]


class TamarindInputError(ValueError):
    """An input problem the customer can fix; the message is shown as-is."""


def require_numeric_target(df, column, run_kind="a regression run"):
    """Reject a training target column that holds any non-numeric value (utils.py:2058)."""
    values = df[column]
    numeric = pd.to_numeric(values, errors="coerce")
    # inf/-inf parse as numbers but train on an infinite loss just the same.
    bad = values[(numeric.isna() | numeric.isin([float("inf"), float("-inf")])) & values.notna()]
    if len(bad):
        examples = ", ".join(sorted(set(bad.astype(str)))[:5])
        raise TamarindInputError(
            f"Property column '{column}' must contain only numbers for {run_kind}, "
            f"but {len(bad)} of {len(values)} value(s) are non-numeric (e.g. {examples}). "
            f"Pick a numeric column, or fix or remove those rows and resubmit."
        )


# The three user-chosen columns are renamed ONCE, together, to these canonical names, so a header that happens to be one of the names
# this tool adds (`seq`, `full_seq`) or the trainer's fixed target (`label`) cannot collide with anything: the frame holds exactly
# these three columns and prepare_training_set adds `seq` and `full_seq` to it.
CANONICAL_COLUMNS = ("heavy", "light", "label")


def check_input_table(csv_path, heavy_col, light_col, label_col):
    """get_inputs.nos: the three chosen columns must exist and the label must be numeric. Returns the three-column frame, its
    columns renamed to CANONICAL_COLUMNS (heavy, light, label) in one step (the user's headers never reach the trainer)."""
    if not csv_path or not os.path.exists(str(csv_path)):
        raise TamarindInputError("CSV file not found")
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        raise TamarindInputError("The uploaded CSV is empty. It needs a header row and one row per antibody.") from None
    missing = [c for c in (heavy_col, light_col, label_col) if c not in df.columns]
    if missing:
        raise TamarindInputError(
            f"Column(s) {', '.join(map(repr, missing))} not found in the uploaded CSV. "
            f"Columns found: {', '.join(map(str, df.columns))}."
        )
    roles = {}
    for role, column in (("heavy chain", heavy_col), ("light chain", light_col), ("label", label_col)):
        if column in roles:
            # One header for two roles was never a usable run (the same sequences as both chains align as nothing, a sequence column
            # as the label is not numeric); say so instead of building a frame with one column fewer.
            raise TamarindInputError(
                f"The {roles[column]} column and the {role} column are both '{column}'. Choose a different column for each of "
                "the heavy chain, the light chain and the label."
            )
        roles[column] = role
    if df.empty:
        # Before alignment: with no rows process_dataframe_with_alignment builds a frame without `seq` and dies on a bare KeyError.
        raise TamarindInputError("The uploaded CSV has a header but no data rows. It needs one row per antibody.")
    # NOS trains a guidance head on the label (StandardScaler -> regression), so a text column died in sklearn as a
    # bare "could not convert string to float". Blank labels are left alone here, as before.
    require_numeric_target(df, label_col, "the NOS guidance label")
    return pd.DataFrame({"heavy": df[heavy_col], "light": df[light_col], "label": df[label_col]})


# ---------------------------------------------------------------------------------------------------------------
# run_scripts/preprocess_nos.py, unchanged except that anarci is imported where it is first needed
# ---------------------------------------------------------------------------------------------------------------

def align_with_anarci(chain_sequence):
    import anarci as an

    # Species currently restricted to the most common in our affinity set,
    # but can expand this as appropriate
    renumbered_aho = list(
        an.run_anarci(
            seq=chain_sequence,
            scheme="aho",
            assign_germline=True,
            allowed_species=ALLOWED_SPECIES,
            ncpu=1,  # os.cpu_count(),
        )
    )
    # Anarci returns a list even though we processed only 1 sequence, so remove the extra index
    for i in range(len(renumbered_aho)):
        renumbered_aho[i] = renumbered_aho[i][0]

    return renumbered_aho


def align_chain(seq, chain_id):
    alignment = align_with_anarci(seq)
    species = alignment[2][0]["species"]
    if species not in ALLOWED_SPECIES:
        raise Exception(f"Skipping because species is {species}")  # noqa: TRY002

    aligned = "".join([x[1] for x in alignment[1][0][0]])
    if len(aligned) != 149 and chain_id == "H":
        raise Exception(f"Skipping because length is {len(aligned)}")  # noqa: TRY002
    if len(aligned) != 148 and chain_id == "L":
        raise Exception(f"Skipping because length is {len(aligned)}")  # noqa: TRY002

    return aligned


def process_antibody_row(heavy_seq, light_seq, verbose=False):
    """Process a single antibody row through alignment"""
    try:
        # Align heavy and light chains
        heavy_aligned = align_chain(heavy_seq, "H")
        light_aligned = align_chain(light_seq, "L")

        # Create full_seq with special tokens
        full_seq = " ".join(["[AbHC]"] + list(heavy_aligned) + ["[AbLC]"] + list(light_aligned) + ["[Ag]"])

        # Create concatenated seq
        seq = heavy_seq + light_seq

        return seq, full_seq

    except Exception as e:  # noqa: BLE001
        if verbose:
            print(f"Error processing row: {e}")
        return None, None


def process_dataframe_with_alignment(df, heavy_col, light_col, verbose=False):
    """Process entire dataframe with alignment for each row"""
    results = []

    for idx, row in df.iterrows():
        if verbose and idx % 100 == 0:
            print(f"Processing row {idx}/{len(df)}")

        seq, full_seq = process_antibody_row(row[heavy_col], row[light_col], verbose)

        results.append({"seq": seq, "full_seq": full_seq})

    # Add new columns to dataframe
    results_df = pd.DataFrame(results)
    df["seq"] = results_df["seq"]
    df["full_seq"] = results_df["full_seq"]

    # Remove rows where alignment failed
    df = df.dropna(subset=["seq", "full_seq"])

    return df


def check_trainable(aligned, n_input, label_col, label_name=None):
    """Refuse, before training starts, what would train on nothing or on NaN (not in the built-in tool, which let both through).

    Only rows that survived alignment count, so a blank label on a row ANARCI drops anyway is still accepted, as before.
    * fewer than two aligned rows: int(0.8 * n) leaves an empty train split (n=1) or n=0 leaves nothing, and the trainer then fails
      deep inside StandardScaler or the DataLoader;
    * a blank label: it survives StandardScaler as NaN and turns the regression loss, and with it every weight, into NaN as soon as
      the row lands in a batch that trains the regression head.
    `label_col` is the column to read; `label_name` (default the same) is the user's header, shown in the message.
    """
    label_name = label_name or label_col
    if len(aligned) < 2:
        raise TamarindInputError(
            f"Only {len(aligned)} of the {n_input} antibodies could be aligned to AHo numbering (heavy chain 149 positions, light "
            "chain 148; rabbit, rat, mouse, human, rhesus or camel), and at least 2 are needed to split the data into training "
            "and validation sets. Check the heavy and light chain columns, then resubmit."
        )
    blank = aligned[aligned[label_col].isna()]
    if len(blank):
        rows = ", ".join(str(int(i) + 1) for i in blank.index[:5])
        raise TamarindInputError(
            f"Label column '{label_name}' has {len(blank)} blank value(s) among the {len(aligned)} antibodies that could be aligned "
            f"(data rows {rows}{', ...' if len(blank) > 5 else ''}, counting the first row after the header as 1). A blank label "
            "cannot be trained on. Fill them in or remove those rows, then resubmit."
        )


def prepare_training_set(csv_path, heavy_col, light_col, label_col, out_dir):
    """input.csv -> train.csv and valid.csv in out_dir (preprocess_nos.py `__main__`, get_inputs.nos before it).

    Rows whose heavy or light chain ANARCI cannot align to AHo (149 / 148 positions, species rabbit/rat/mouse/human/
    rhesus/camel) are dropped silently, as in the built-in tool (counts are printed). The label column is renamed to
    `label`, the rows are shuffled with random_state=42 and split 80/20."""
    df = check_input_table(csv_path, heavy_col, light_col, label_col)
    print(f"Original dataframe shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # check_input_table already renamed the three chosen columns to heavy, light and label, in one step. The label column name flows
    # into a Hydra CLI override (target_cols=[label]); spaces or other special characters in the user's column name break Hydra's
    # override grammar, and a user header equal to `label`, `seq` or `full_seq` would collide with a column used below.
    df_processed = process_dataframe_with_alignment(df, "heavy", "light", verbose=True)
    print(f"Processed dataframe shape: {df_processed.shape}")
    check_trainable(df_processed, len(df), "label", label_name=label_col)

    # Create train-validation split
    shuffled_df = df_processed.sample(frac=1, random_state=42).reset_index(drop=True)
    train_size = int(0.8 * len(shuffled_df))

    train_df = shuffled_df[:train_size]
    valid_df = shuffled_df[train_size:]

    out_dir = os.fspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    train_df.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    valid_df.to_csv(os.path.join(out_dir, "valid.csv"), index=False)

    print(f"Train set: {len(train_df)} samples")
    print(f"Validation set: {len(valid_df)} samples")
    print("Saved train.csv and valid.csv")
    return train_df, valid_df
