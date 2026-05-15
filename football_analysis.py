# ============================================================
#   Football Stats Analysis — Portfolio Project
#   Python 3.12 | pandas | matplotlib | seaborn
# ============================================================
#
#   SETUP — run once in your terminal:
#   pip install pandas matplotlib seaborn
#
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

# ============================================================
# 1.  GENERATE DATASET
# ============================================================
np.random.seed(7)
n = 200

teams = [
    "Man City", "Liverpool", "Arsenal", "Chelsea",
    "Man Utd", "Tottenham", "Newcastle", "Aston Villa",
    "Brighton", "West Ham"
]
positions = ["Forward", "Midfielder", "Defender", "Goalkeeper"]

names = [f"Player_{i:03d}" for i in range(n)]

team       = np.random.choice(teams, n)
position   = np.random.choice(positions, n, p=[0.25, 0.35, 0.30, 0.10])
age        = np.random.randint(18, 36, n)
matches    = np.random.randint(10, 38, n)
goals      = np.where(position == "Goalkeeper", 0,
             np.where(position == "Defender",   np.random.randint(0, 5,  n),
             np.where(position == "Midfielder", np.random.randint(0, 15, n),
                                                np.random.randint(2, 30, n))))
assists    = np.where(position == "Goalkeeper", 0,
             np.random.randint(0, 15, n))
yellow     = np.random.randint(0, 10, n)
red        = np.random.randint(0, 3,  n)
pass_acc   = np.round(np.random.uniform(60, 95, n), 1)
rating     = np.round(np.random.uniform(6.0, 9.5, n), 2)
market_val = np.round(np.random.uniform(1, 120, n), 1)   # in millions €

df = pd.DataFrame({
    "Name":           names,
    "Team":           team,
    "Position":       position,
    "Age":            age,
    "Matches":        matches,
    "Goals":          goals,
    "Assists":        assists,
    "Yellow Cards":   yellow,
    "Red Cards":      red,
    "Pass Accuracy":  pass_acc,
    "Rating":         rating,
    "Market Value(M)":market_val,
})

df.to_csv("football_players.csv", index=False)
print("✅ Dataset created — football_players.csv")
print(f"   {df.shape[0]} players  |  {df.shape[1]} columns\n")
print(df.head())

# ============================================================
# 2.  DATA CLEANING
# ============================================================
df["Goals per Match"]   = (df["Goals"]   / df["Matches"]).round(2)
df["Assists per Match"] = (df["Assists"] / df["Matches"]).round(2)

print("\n--- Missing values ---")
print(df.isnull().sum().to_string())

# ============================================================
# 3.  ANALYTICAL QUERIES
# ============================================================

# ── Query 1: Top 10 goal scorers ────────────────────────────
print("\n" + "="*50)
print("QUERY 1 — Top 10 Goal Scorers")
print("="*50)
top_scorers = (
    df[["Name", "Team", "Position", "Goals", "Matches"]]
    .sort_values("Goals", ascending=False)
    .head(10)
    .reset_index(drop=True)
)
top_scorers.index += 1
print(top_scorers.to_string())

# ── Query 2: Best team by average player rating ─────────────
print("\n" + "="*50)
print("QUERY 2 — Best Team by Avg Player Rating")
print("="*50)
team_rating = (
    df.groupby("Team")["Rating"]
    .mean()
    .round(2)
    .sort_values(ascending=False)
    .reset_index()
    .rename(columns={"Rating": "Avg Rating"})
)
team_rating.index += 1
print(team_rating.to_string())

# ── Query 3: Goals & assists by position ────────────────────
print("\n" + "="*50)
print("QUERY 3 — Goals & Assists by Position")
print("="*50)
pos_stats = (
    df.groupby("Position")
    .agg(
        Total_Goals=("Goals", "sum"),
        Total_Assists=("Assists", "sum"),
        Avg_Rating=("Rating", "mean"),
        Players=("Name", "count"),
    )
    .round(2)
    .sort_values("Total_Goals", ascending=False)
)
print(pos_stats.to_string())

# ── Query 4: Most disciplined teams (fewest cards) ──────────
print("\n" + "="*50)
print("QUERY 4 — Most Disciplined Teams (Fewest Cards)")
print("="*50)
discipline = (
    df.groupby("Team")
    .agg(
        Yellow_Cards=("Yellow Cards", "sum"),
        Red_Cards=("Red Cards", "sum"),
    )
    .assign(Total_Cards=lambda x: x["Yellow_Cards"] + x["Red_Cards"])
    .sort_values("Total_Cards")
    .reset_index()
)
print(discipline.to_string(index=False))

# ── Query 5: Top 5 players by market value ──────────────────
print("\n" + "="*50)
print("QUERY 5 — Top 5 Players by Market Value")
print("="*50)
top_value = (
    df[["Name", "Team", "Position", "Age", "Rating", "Market Value(M)"]]
    .sort_values("Market Value(M)", ascending=False)
    .head(5)
    .reset_index(drop=True)
)
top_value.index += 1
print(top_value.to_string())

# ── Query 6: Average pass accuracy by position ──────────────
print("\n" + "="*50)
print("QUERY 6 — Avg Pass Accuracy by Position")
print("="*50)
pass_by_pos = (
    df.groupby("Position")["Pass Accuracy"]
    .mean()
    .round(2)
    .sort_values(ascending=False)
    .reset_index()
    .rename(columns={"Pass Accuracy": "Avg Pass Accuracy (%)"})
)
print(pass_by_pos.to_string(index=False))

# ============================================================
# 4.  VISUALIZATIONS
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("⚽ Football Stats Dashboard", fontsize=20, fontweight="bold", y=1.01)

# Chart 1 — Top 10 Scorers
ax1 = axes[0, 0]
top10 = df.nlargest(10, "Goals")
sns.barplot(data=top10, y="Name", x="Goals", ax=ax1, palette="Reds_r")
ax1.set_title("Top 10 Goal Scorers")
ax1.set_xlabel("Goals")
ax1.set_ylabel("")

# Chart 2 — Avg Rating by Team
ax2 = axes[0, 1]
sns.barplot(data=team_rating, x="Avg Rating", y="Team", ax=ax2, palette="Blues_r")
ax2.set_title("Avg Player Rating by Team")
ax2.set_xlabel("Avg Rating")
ax2.set_ylabel("")
ax2.set_xlim(6, 9)

# Chart 3 — Goals by Position
ax3 = axes[0, 2]
sns.barplot(data=pos_stats.reset_index(), x="Position", y="Total_Goals", ax=ax3, palette="Set2")
ax3.set_title("Total Goals by Position")
ax3.set_xlabel("")

# Chart 4 — Cards by Team
ax4 = axes[1, 0]
discipline_melt = discipline.melt(id_vars="Team", value_vars=["Yellow_Cards", "Red_Cards"],
                                   var_name="Card Type", value_name="Count")
sns.barplot(data=discipline_melt, x="Count", y="Team", hue="Card Type", ax=ax4,
            palette={"Yellow_Cards": "#f5c518", "Red_Cards": "#e63946"})
ax4.set_title("Cards per Team")
ax4.set_xlabel("Total Cards")
ax4.set_ylabel("")

# Chart 5 — Market Value Distribution
ax5 = axes[1, 1]
sns.histplot(df["Market Value(M)"], bins=20, ax=ax5, color="#2196f3", kde=True)
ax5.set_title("Player Market Value Distribution")
ax5.set_xlabel("Market Value (€M)")

# Chart 6 — Rating vs Goals scatter
ax6 = axes[1, 2]
colors = {"Forward": "#e63946", "Midfielder": "#2196f3",
          "Defender": "#4caf50", "Goalkeeper": "#ff9800"}
for pos, grp in df.groupby("Position"):
    ax6.scatter(grp["Goals"], grp["Rating"], label=pos,
                color=colors[pos], alpha=0.6, s=40)
ax6.set_title("Goals vs Player Rating")
ax6.set_xlabel("Goals")
ax6.set_ylabel("Rating")
ax6.legend(fontsize=8)

plt.tight_layout()
plt.savefig("football_dashboard.png", bbox_inches="tight")
print("\n✅ Dashboard saved as 'football_dashboard.png'")
plt.show()

# ============================================================
# 5.  KEY FINDINGS
# ============================================================
best_team    = team_rating.iloc[0]["Team"]
top_scorer   = df.loc[df["Goals"].idxmax(), "Name"]
most_goals   = df["Goals"].max()
best_passer  = pass_by_pos.iloc[0]["Position"]
cleanest     = discipline.iloc[0]["Team"]

print("\n" + "="*50)
print("KEY FINDINGS")
print("="*50)
print(f"  ⚽ Top scorer         : {top_scorer} ({most_goals} goals)")
print(f"  🏆 Best rated team    : {best_team}")
print(f"  🎯 Best passing pos   : {best_passer}")
print(f"  🟨 Most disciplined   : {cleanest}")
print("="*50)
