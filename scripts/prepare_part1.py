# AI attribution: parts of this file were drafted with AI assistance and then reviewed,
# tested and run by the team.
# Cleaning rules follow the dataset authors' rps_human_data_processing.R.
from pathlib import Path

import pandas as pd
from IPython.display import display
from sklearn.model_selection import train_test_split

DATA_URL = (
    'https://raw.githubusercontent.com/erik-brockbank/hm_rps_public/master/'
    'data/human_data/rps_human_trial_data.csv'
)
SEED = 340
N_ROUNDS = 300
MOVES = {'rock': 0, 'paper': 1, 'scissors': 2}
OUTCOMES = {'win': 0, 'tie': 1, 'loss': 2}
KEYS = ['game_id', 'round_index']

raw = pd.read_csv(DATA_URL, usecols=[
    *KEYS, 'player_id', 'is_bot', 'bot_strategy', 'sona_survey_code',
    'round_begin_ts', 'player_move', 'player_outcome',
])
humans = raw.loc[raw['is_bot'].eq(0)].copy()
bots = raw.loc[raw['is_bot'].eq(1)].copy()

# Require one row for every round from both players before joining.
def complete_games(trials):
    progress = trials.groupby('game_id')['round_index'].agg(['size', 'nunique', 'min', 'max'])
    complete = (
        progress['size'].eq(N_ROUNDS) & progress['nunique'].eq(N_ROUNDS)
        & progress['min'].eq(1) & progress['max'].eq(N_ROUNDS)
    )
    return progress.index[complete]

complete = complete_games(humans).intersection(complete_games(bots))
participants = humans.loc[
    humans['game_id'].isin(complete) & humans['round_index'].eq(N_ROUNDS),
    ['game_id', 'player_id', 'bot_strategy', 'sona_survey_code', 'round_begin_ts'],
].sort_values(['round_begin_ts', 'game_id'])

# Use survey codes only to find repeat games. Keep the earliest completed game.
known_code = participants['sona_survey_code'].notna()
repeated_code = known_code & participants['sona_survey_code'].duplicated()
participants = participants.loc[~repeated_code].drop_duplicates('player_id')
participants = participants[['game_id', 'player_id', 'bot_strategy']].sort_values('game_id')
assert participants['player_id'].notna().all() and participants['bot_strategy'].notna().all()

rounds = humans.loc[
    humans['game_id'].isin(participants['game_id']),
    [*KEYS, 'player_id', 'bot_strategy', 'player_move', 'player_outcome'],
].merge(
    bots.loc[bots['game_id'].isin(participants['game_id']), [*KEYS, 'player_move']]
    .rename(columns={'player_move': 'bot_raw_move'}),
    on=KEYS, validate='one_to_one',
).sort_values(KEYS).reset_index(drop=True)
assert len(rounds) == len(participants) * N_ROUNDS
assert rounds.groupby('game_id')['player_id'].nunique().eq(1).all()
assert rounds.groupby('game_id')['bot_strategy'].nunique().eq(1).all()

# Keep timeouts in place. A supervised target or history may not use a missing move.
for source, target in [('player_move', 'human_move'), ('bot_raw_move', 'bot_move')]:
    labels = rounds[source].astype('string').str.strip().str.lower()
    unknown = labels.dropna().loc[~labels.dropna().isin([*MOVES, 'none', ''])].unique()
    assert len(unknown) == 0, f'Unexpected move labels in {source}: {list(unknown)}'
    rounds[target] = labels.map(MOVES).fillna(-1).astype('int8')

rounds['outcome'] = (
    rounds['player_outcome'].astype('string').str.strip().str.lower()
    .map(OUTCOMES).fillna(-1).astype('int8')
)
valid_pair = rounds[['human_move', 'bot_move']].ge(0).all(axis=1)
rounds.loc[~valid_pair, 'outcome'] = -1
assert rounds.loc[valid_pair, 'outcome'].ge(0).all()
rounds['valid_window_round'] = valid_pair & rounds['outcome'].ge(0)
rounds = rounds.drop(columns=['player_move', 'bot_raw_move', 'player_outcome'])

# Split unique participants, stratifying on the seven opponent strategies.
train, held_out = train_test_split(
    participants, test_size=0.30, random_state=SEED, stratify=participants['bot_strategy'],
)
val, test = train_test_split(
    held_out, test_size=0.50, random_state=SEED, stratify=held_out['bot_strategy'],
)
participant_split = pd.concat([
    train.assign(split='train'), val.assign(split='val'), test.assign(split='test'),
]).sort_values('game_id')
assert participant_split['player_id'].is_unique
assert participant_split['game_id'].is_unique and len(participant_split) == len(participants)
split = participant_split.set_index('game_id')['split'].to_dict()
rounds['split'] = rounds['game_id'].map(split)
assert rounds['split'].notna().all()

# Match the paper's scoring cohort. Use the same eligible targets for every history length.
valid_span = rounds.groupby('game_id')['valid_window_round'].transform(
    lambda valid: valid.rolling(11, min_periods=11).sum().eq(11)
)
rounds['eligible_target'] = rounds['round_index'].ge(11) & valid_span
train_share = (
    rounds.loc[rounds['split'].eq('train') & rounds['human_move'].ge(0), 'human_move']
    .value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).mul(100)
)
counts = participant_split['split'].value_counts().reindex(['train', 'val', 'test'])
table_1 = pd.DataFrame({
    'Quantity': [
        'Participants', 'Rounds per participant', 'Human decisions', 'Human timeouts',
        'Bot strategies', 'Train / validation / test participants',
        'Train move share (R / P / S)', 'Eligible test targets (10-round history)', 'Split seed',
    ],
    'Value': [
        len(participants), N_ROUNDS, int(rounds['human_move'].ge(0).sum()),
        int(rounds['human_move'].lt(0).sum()), participants['bot_strategy'].nunique(),
        ' / '.join(counts.astype(str)), ' / '.join(f'{share:.2f}%' for share in train_share),
        int(rounds.loc[rounds['split'].eq('test'), 'eligible_target'].sum()), SEED,
    ],
})

out_dir = Path('part1_outputs')
out_dir.mkdir(exist_ok=True)
participant_split.drop(columns='player_id').to_csv(out_dir / 'participant_split.csv', index=False)
rounds.drop(columns='player_id').to_csv(out_dir / 'cleaned_rounds.csv', index=False)
table_1.to_csv(out_dir / 'table_1.csv', index=False)
print(f'Excluded {humans.game_id.nunique() - len(complete)} incomplete games and '
      f'{len(complete) - len(participants)} repeat games.')
display(table_1)
display(pd.crosstab(participant_split['bot_strategy'], participant_split['split'])
        .reindex(columns=['train', 'val', 'test']))
print(f'Wrote handoff files to {out_dir.resolve()}')
