import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
df = pd.read_csv(r"C:\Users\srina\Downloads\IOH_data_coord_app.csv")
##Plot-1 for missing values
plt.figure(figsize=(6, 4))
missing_counts = {
    "collegeName": df["collegeName"].isnull().sum(),
    "companyName": df["companyName"].isnull().sum(),
    "registerType": df["registerType"].isnull().sum(),
    "category": df["category"].isnull().sum(),
    "state": df["state"].isnull().sum(),
    "city": df["city"].isnull().sum(),
    "groupSize": df["groupSize"].isnull().sum(),
}
missing_series = pd.Series(missing_counts)
missing_series = missing_series[missing_series > 0]
plt.bar(missing_series.index, missing_series.values, color=["steelblue", "salmon"])
plt.title("Number of Missing Values per Column")
plt.xlabel("Column")
plt.ylabel("Missing Count")
plt.tight_layout()
plt.savefig("plot1_missing_values.png", dpi=150)
plt.show()
##Plot-2 group size vs probability
plt.figure(figsize=(8, 4))
bins = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1000]
labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "10+"]
df["sizeGroup"] = pd.cut(df["groupSize"], bins=bins, labels=labels)
group_pct = df.groupby("sizeGroup", observed=False)["isPresent"].mean() * 100
plt.bar(group_pct.index.astype(str), group_pct.values, color="mediumseagreen")
plt.title("Group Size vs Percentage Who Came")
plt.xlabel("Group Size")
plt.ylabel("% Who Came")
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
plt.tight_layout()
plt.savefig("plot2_groupsize_vs_came.png", dpi=150)
plt.show()
##Plot-3 state dependence on attendence
plt.figure(figsize=(10, 5))
state_df = df[df["state"] != "Other"]
state_total = state_df.groupby("state")["isPresent"].count()
state_came = state_df.groupby("state")["isPresent"].sum()
state_pct = (state_came / state_total) * 100
states = state_total.index.tolist()
x = np.arange(len(states))
width = 0.35
plt.bar(x - width / 2, state_total.values, width=width, label="Total Registered", color="steelblue")
plt.bar(x + width / 2, state_came.values, width=width, label="Actually Came", color="coral")
for i, (total, came, pct) in enumerate(zip(state_total.values, state_came.values, state_pct.values)):
    plt.text(i - width / 2, total + 5, str(total), ha="center", fontsize=8)
    plt.text(i + width / 2, came + 5, f"{pct:.1f}%", ha="center", fontsize=8)
plt.xticks(x, states, rotation=20, ha="right")
plt.title("State vs Total Registered and Actually Came")
plt.xlabel("State")
plt.ylabel("Number of People")
plt.legend()
plt.tight_layout()
plt.savefig("plot3_state_double_bar.png", dpi=150)
plt.show()
##Plot-4 Information given vs attendance percentage
plt.figure(figsize=(6, 4))
has_college = df[df["collegeName"].notna() & df["companyName"].isna()]
has_company = df[df["companyName"].notna() & df["collegeName"].isna()]
has_neither = df[df["collegeName"].isna() & df["companyName"].isna()]
pct_college = has_college["isPresent"].mean() * 100
pct_company = has_company["isPresent"].mean() * 100
pct_neither = has_neither["isPresent"].mean() * 100
labels = ["Mentioned\nCollege", "Mentioned\nCompany", "Mentioned\nNeither"]
values = [pct_college, pct_company, pct_neither]
colors = ["cornflowerblue", "mediumorchid", "lightcoral"]
plt.bar(labels, values, color=colors)
plt.title("% Who Came based on Institute Info Provided")
plt.ylabel("% Who Came")
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
plt.ylim(0, 100)
for i, v in enumerate(values):
    plt.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("plot4_institute_vs_came.png", dpi=150)
plt.show()
##Plot-5 Category vs attendance percentage
plt.figure(figsize=(8, 4))
cat_pct = df.groupby("category")["isPresent"].mean() * 100
cat_pct = cat_pct.sort_values(ascending=False)
plt.bar(cat_pct.index, cat_pct.values, color="teal")
plt.title("Category of Crowd vs Percentage Who Came")
plt.xlabel("Category")
plt.ylabel("% Who Came")
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
plt.xticks(rotation=15, ha="right")
for i, v in enumerate(cat_pct.values):
    plt.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("plot5_category_vs_came.png", dpi=150)
plt.show()
##Plot-6 Distance vs attendance percentage for TN cities
city_distances = {
    "Chennai": 0,
    "Chengalpattu": 60,
    "Kanchipuram": 72,
    "Tiruvallur": 42,
    "Thiruvallur": 42,
    "Vellore": 135,
    "Coimbatore": 505,
    "Tirupati": 130,
    "Nellore": 175,
    "Vijayawada": 350,
    "Guntur": 390,
    "Bangalore": 346,
    "Hyderabad": 626,
    "Visakhapatnam": 793,
    "Kakinada": 870,
}
tn_cities = ["Chennai", "Chengalpattu", "Kanchipuram", "Tiruvallur", "Thiruvallur", "Vellore", "Coimbatore"]
non_tn_cities = ["Tirupati", "Nellore", "Vijayawada", "Guntur", "Bangalore", "Hyderabad", "Visakhapatnam", "Kakinada"]
city_df = df[df["city"].isin(city_distances.keys())].copy()
city_df["distance"] = city_df["city"].map(city_distances)
city_pct = city_df.groupby(["city", "distance"])["isPresent"].mean() * 100
city_pct = city_pct.reset_index()
city_pct.columns = ["city", "distance", "pct_came"]
tn_data = city_pct[city_pct["city"].isin(tn_cities)].sort_values("distance")
non_tn_data = city_pct[city_pct["city"].isin(non_tn_cities)].sort_values("distance")
plt.figure(figsize=(9, 5))
plt.scatter(tn_data["distance"], tn_data["pct_came"], color="darkorange", s=100, zorder=5)
plt.plot(tn_data["distance"], tn_data["pct_came"], color="darkorange", alpha=0.5, linestyle="--")
for _, row in tn_data.iterrows():
    plt.annotate(row["city"], (row["distance"], row["pct_came"]),
                 textcoords="offset points", xytext=(5, 5), fontsize=8)
plt.title("Tamil Nadu Cities - Distance from Chennai vs % Who Came")
plt.xlabel("Distance from Chennai (km)")
plt.ylabel("% Who Came")
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
plt.tight_layout()
plt.savefig("plot6_tn_distance_vs_came.png", dpi=150)
plt.show()
##Plot-7 Distance vs Attendance for non TN cities
plt.figure(figsize=(9, 5))
plt.scatter(non_tn_data["distance"], non_tn_data["pct_came"], color="steelblue", s=100, zorder=5)
plt.plot(non_tn_data["distance"], non_tn_data["pct_came"], color="steelblue", alpha=0.5, linestyle="--")
for _, row in non_tn_data.iterrows():
    plt.annotate(row["city"], (row["distance"], row["pct_came"]),
                 textcoords="offset points", xytext=(5, 5), fontsize=8)
plt.title("Non Tamil Nadu Cities - Distance from Chennai vs % Who Came")
plt.xlabel("Distance from Chennai (km)")
plt.ylabel("% Who Came")
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
plt.tight_layout()
plt.savefig("plot7_non_tn_distance_vs_came.png", dpi=150)
plt.show()