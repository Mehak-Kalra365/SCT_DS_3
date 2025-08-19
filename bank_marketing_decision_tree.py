import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)
from dash import Dash, dcc, html, Input, Output
import dash_bootstrap_components as dbc
import io, base64

# ========================
# STEP 1: Load Data
# ========================
df = pd.read_csv("bank+marketing/bank/bank.csv", sep=";")

# Encode categorical variables
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop("y_yes", axis=1)
y = df_encoded["y_yes"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# StandardScaler for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ========================
# STEP 2: Models
# ========================
clf = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
log = LogisticRegression(max_iter=2000).fit(X_train_scaled, y_train)

models = {
    "Decision Tree": clf,
    "Random Forest": rf,
    "Logistic Regression": log
}

# ========================
# STEP 3: Results
# ========================
results = []
roc_fig = go.Figure()
pr_fig = go.Figure()

for name, model in models.items():
    if name == "Logistic Regression":
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_test, probs)

    results.append({"Model": name, "Accuracy": acc, "AUC": roc_auc})

    # ROC plot
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={roc_auc:.2f})"))

    # PR plot
    pr_fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=name))

# ROC diagonal line
roc_fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(dash="dash"), showlegend=False))
roc_fig.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")

# PR Curve layout
pr_fig.update_layout(title="Precision-Recall Curves", xaxis_title="Recall", yaxis_title="Precision")

results_df = pd.DataFrame(results)

# ========================
# STEP 4: Decision Tree Image (Matplotlib → Base64)
# ========================
def get_tree_image(model, feature_names, class_names):
    fig, ax = plt.subplots(figsize=(18, 10))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        fontsize=8,
        ax=ax
    )
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    data = base64.b64encode(buf.getbuffer()).decode("utf8")
    return f"data:image/png;base64,{data}"

tree_img = get_tree_image(clf, X.columns, ["No", "Yes"])

# ========================
# DASHBOARD APP
# ========================
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    html.H1("📊 Bank Marketing - Classifier Dashboard", className="text-center my-4"),

    dcc.Tabs(id="tabs", value="tab1", children=[
        dcc.Tab(label="📌 Dataset Overview", value="tab1"),
        dcc.Tab(label="🌳 Model Performance", value="tab2"),
        dcc.Tab(label="📈 ROC & PR Curves", value="tab3"),
        dcc.Tab(label="🌲 Decision Tree Visualization", value="tab4"),   # ✅ NEW TAB
    ]),

    html.Div(id="tabs-content", className="mt-4")
], fluid=True)

@app.callback(
    Output("tabs-content", "children"),
    [Input("tabs", "value")]
)
def update_tab(tab):
    if tab == "tab1":
        return html.Div([
            html.H3("Dataset Sample"),
            dcc.Markdown(f"**Shape:** {df.shape}"),
            dcc.Markdown("### First 10 Rows"),
            dbc.Table.from_dataframe(df.head(10), striped=True, bordered=True, hover=True),
            dcc.Graph(figure=px.histogram(df, x="age", nbins=30, title="Age Distribution", color="y"))
        ])

    elif tab == "tab2":
        return html.Div([
            html.H3("Model Comparison"),
            dbc.Table.from_dataframe(results_df.round(4), striped=True, bordered=True, hover=True),
            dcc.Graph(figure=px.bar(results_df, x="Model", y="Accuracy", color="Model", text_auto=True, title="Model Accuracy"))
        ])

    elif tab == "tab3":
        return html.Div([
            html.H3("ROC & PR Curves"),
            dcc.Graph(figure=roc_fig),
            dcc.Graph(figure=pr_fig)
        ])

    elif tab == "tab4":   # ✅ Tree Visualization Tab
        return html.Div([
            html.H3("🌳 Decision Tree Visualization"),
            html.Img(src=tree_img, style={"width": "100%", "height": "auto"})
        ])

if __name__ == "__main__":
    app.run(debug=True)
