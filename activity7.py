# ============================================
# ComProg1 - Activity 7 Data Visualization
# Student: Nathaniel Martinez TUPM-25-0860
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.animation import FuncAnimation, PillowWriter

# --- Setup ---
student_name = "Nathaniel Martinez"
student_id = "TUPM-25-0860"
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("spotify_top_1000_tracks.csv", encoding="utf-8")
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['release_year'] = df['release_date'].dt.year
df['decade'] = (df['release_year'] // 10) * 10
df['track_name'] = df['track_name'].str.strip()
df['artist'] = df['artist'].str.strip()
df['album'] = df['album'].str.strip()

# --- Activity Functions ---
def activity1():
    df['duration_min'].plot(kind='hist', bins=30, color='indianred', alpha=0.7)
    plt.title(f"{student_name} ({student_id})\nHistogram of Song Duration")
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("outputs/activity1_histogram.png")
    plt.close()

def activity2():
    sns.boxplot(x='decade', y='popularity', data=df, palette='coolwarm')
    plt.title(f"{student_name} ({student_id})\nBoxplot of Popularity by Decade")
    plt.xlabel("Decade")
    plt.ylabel("Popularity Score")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("outputs/activity2_boxplot.png")
    plt.close()

def activity3():
    sns.countplot(y='artist', data=df, order=df['artist'].value_counts().head(10).index, palette='viridis')
    plt.title(f"{student_name} ({student_id})\nTop 10 Artists by Song Count")
    plt.tight_layout()
    plt.savefig("outputs/activity3_top_artists.png")
    plt.close()

def activity4():
    df['decade'] = df['decade'].astype(str)   # convert to categorical labels
    sns.violinplot(data=df, x='duration_min', y='decade', palette='coolwarm', scale='width')
    plt.title(f"{student_name} ({student_id})\nDistribution of Song Duration by Decade")
    plt.tight_layout()
    plt.savefig("outputs/activity4_violin.png")
    plt.close()

def activity5():
    avg_pop = df.groupby('decade')['popularity'].mean()
    avg_pop.plot(kind='line', color='royalblue', marker='o')
    plt.title(f"{student_name} ({student_id})\nAverage Popularity per Decade")
    plt.xlabel("Decade")
    plt.ylabel("Average Popularity")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("outputs/activity5_avg_pop.png")
    plt.close()

def activity6():
    count_by_year = df['release_year'].value_counts().sort_index()
    count_by_year.plot(kind='area', color='darkorange', alpha=0.7)
    plt.title(f"{student_name} ({student_id})\nNumber of Songs Over Time")
    plt.xlabel("Year")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/activity6_area.png")
    plt.close()

def activity7():
    g = sns.FacetGrid(df, col='decade', col_wrap=4, height=3)
    g.map_dataframe(sns.scatterplot, x='duration_min', y='popularity', color='navy')
    g.fig.suptitle(f"{student_name} ({student_id})\nPopularity vs Duration per Decade", y=1.02)
    plt.savefig("outputs/activity7_scatter_decade.png")
    plt.close()

def activity8():
    longest = df.nlargest(10, 'duration_min')
    plt.stem(longest['track_name'], longest['duration_min'], linefmt='#888888', markerfmt='o', basefmt=" ")
    plt.xticks(rotation=90)
    plt.title(f"{student_name} ({student_id})\nTop 10 Longest Songs")
    plt.ylabel("Duration (minutes)")
    plt.tight_layout()
    plt.savefig("outputs/activity8_longest.png")
    plt.close()

def activity9():
    avg_duration = df.groupby('artist')['duration_min'].mean().nlargest(5)
    plt.plot(avg_duration.values, avg_duration.index, 'o', color='darkgreen')
    plt.title(f"{student_name} ({student_id})\nAverage Duration: Top 5 Artists")
    plt.xlabel("Duration (minutes)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("outputs/activity9_avg_duration.png")
    plt.close()

def activity10():
    top3 = df['artist'].value_counts().head(3).index
    crosstab = pd.crosstab(df['decade'], df['artist'])
    crosstab[top3].plot(kind='bar', stacked=True, colormap='coolwarm')
    plt.title(f"{student_name} ({student_id})\nTop 3 Artists by Decade")
    plt.ylabel("Number of Songs")
    plt.tight_layout()
    plt.savefig("outputs/activity10_top3.png")
    plt.close()

def activity11():
    top_tracks = df.nlargest(10, 'popularity')
    plt.barh(top_tracks['track_name'], top_tracks['popularity'], color='steelblue')
    plt.xlabel("Popularity")
    plt.title(f"{student_name} ({student_id})\nTop 10 Tracks by Popularity")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("outputs/activity11_top_tracks.png")
    plt.close()

def activity12():
    top_artists = df['artist'].value_counts().head(3).index
    sns.stripplot(data=df[df['artist'].isin(top_artists)], x='artist', y='duration_min', palette=['#8C1515','#888888','#1598C1'])
    plt.title(f"{student_name} ({student_id})\nDuration of Top Artists")
    plt.tight_layout()
    plt.savefig("outputs/activity12_stripplot.png")
    plt.close()

def activity13():
    top_albums = df['album'].value_counts().head(5)
    colors = ['#8C1515','#888888','#1598C1','#666666','#990000']
    plt.pie(top_albums, labels=top_albums.index, autopct='%1.1f%%', colors=colors)
    plt.title(f"{student_name} ({student_id})\nTop 5 Albums Distribution")
    plt.savefig("outputs/activity13_pie.png")
    plt.close()

def activity14():
    # Select only numeric columns from the dataset
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns

    # Drop rows with missing values
    df_numeric = df[numeric_cols].dropna()

    # Compute correlation matrix
    corr = df_numeric.corr()

    # Plot only if correlation matrix is valid
    if not corr.empty and corr.shape[0] > 1:
        sns.clustermap(corr, annot=True, cmap='viridis', linewidths=.75, figsize=(6,6))
        plt.suptitle(f"{student_name} ({student_id})\nHierarchical Clustering of Numeric Features", y=1.02)
        plt.savefig("outputs/activity14_heatmap.png")
        plt.close()
    else:
        print("⚠️ Skipping Activity 14: Not enough numeric data for clustermap")


def activity15():
    sns.pairplot(df[['duration_min','popularity','release_year']].dropna(), diag_kind='kde')
    plt.suptitle(f"{student_name} ({student_id})\nPair Plot of Key Attributes", y=1.02)
    plt.savefig("outputs/activity15_pairplot.png")
    plt.close()

def activity16():
    df['release_year'].value_counts().sort_index().plot(kind='bar', color='darkorange')
    plt.title(f"{student_name} ({student_id})\nSongs Released per Year")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/activity16_bar.png")
    plt.close()

def activity17():
    sns.swarmplot(data=df.head(50), x='artist', y='popularity', palette='coolwarm')
    plt.title(f"{student_name} ({student_id})\nSwarm Plot of Artist Popularity (Sample 50)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/activity17_swarm.png")
    plt.close()

def activity18():
    plt.hexbin(df['duration_min'], df['popularity'], gridsize=20, cmap='coolwarm', alpha=0.7)
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Popularity")
    plt.title(f"{student_name} ({student_id})\nHexbin Plot of Duration vs Popularity")
    plt.colorbar(label="Count")
    plt.tight_layout()
    plt.savefig("outputs/activity18_hexbin.png")
    plt.close()

def activity19():
    sns.ecdfplot(data=df, x='duration_min', color='royalblue')
    plt.title(f"{student_name} ({student_id})\nECDF of Song Duration")
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Cumulative Probability")
    plt.tight_layout()
    plt.savefig("outputs/activity19_ecdf.png")
    plt.close()

def activity20():
    top3 = df['artist'].value_counts().head(3).index
    avg_artist_decade = df.groupby(['decade','artist'])['popularity'].mean().unstack().fillna(0)
    avg_artist_decade[top3].plot(kind='bar', figsize=(10,6))
    plt.title(f"{student_name} ({student_id})\nAverage Popularity by Decade and Top Artists")
    plt.ylabel("Average Popularity")
    plt.tight_layout()
    plt.savefig("outputs/activity20_avg_artist_decade.png")
    plt.show()

# --- Additional Exercise: Animated Popularity Trend ---
def additional_exercise():
    yearly_popularity = df.groupby('release_year')['popularity'].mean().reset_index().sort_values('release_year')

    fig, ax = plt.subplots(figsize=(10,6))
    line, = ax.plot([], [], color='royalblue', linewidth=2.5)

    ax.set_xlim(yearly_popularity['release_year'].min(), yearly_popularity['release_year'].max())
    ax.set_ylim(0, yearly_popularity['popularity'].max() * 1.1)
    ax.set_title(f"{student_name} ({student_id})\nEvolution of Track Popularity Over Time")
    ax.set_xlabel("Year of Release")
    ax.set_ylabel("Average Popularity")
    ax.grid(True, linestyle="--", alpha=0.7)

    def animate(i):
        x = yearly_popularity['release_year'][:i]
        y = yearly_popularity['popularity'][:i]
        line.set_data(x, y)
        return line,

    ani = FuncAnimation(fig, animate, frames=len(yearly_popularity), interval=100, repeat=False)
    ani.save("outputs/additional_exercise.gif", writer=PillowWriter(fps=10))
    plt.close(fig)
    print("GIF saved successfully at outputs/additional_exercise.gif")

# --- Runner Block ---
if __name__ == "__main__":
    print("Running Activities 1–20 and Additional Exercise...")

    # Activities 1–10
    activity1(); activity2(); activity3(); activity4(); activity5()
    activity6(); activity7(); activity8(); activity9(); activity10()

    # Activities 11–20
    activity11(); activity12(); activity13(); activity14(); activity15()
    activity16(); activity17(); activity18(); activity19(); activity20()

    # Additional Exercise
    additional_exercise()

    print("All outputs generated in the 'outputs/' folder.")