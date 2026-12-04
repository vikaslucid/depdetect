"""Column names shared by every module.

Every dataset, whatever its original format, is converted to a DataFrame with
these columns, so the rest of the code never needs to know where it came from.
"""

TEXT = "text"              # the post / response (str)
LABEL = "label"            # 1 = positive (depression-related), 0 = negative
SOURCE = "source"          # dataset name from the config file
USER = "user_id"           # author id if the dataset has one, else missing
ORIG_SPLIT = "orig_split"  # the split the original dataset put the row in
KEY = "norm_key"           # normalised text, used only for matching duplicates

REQUIRED_COLUMNS = (TEXT, LABEL, SOURCE, ORIG_SPLIT)
