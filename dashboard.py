import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📊", layout="wide")

# Dashboard theme
st.markdown("""
<style>
.stApp { background: #F3F6FA; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1450px; }
h1, h2, h3 { color: #172B4D !important; }
.subtitle { color: #66758A; font-size: 15px; margin-top: -12px; margin-bottom: 24px; }
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E1E8F0; border-radius: 12px;
    padding: 18px 20px; box-shadow: 0 3px 10px rgba(23,43,77,.05);
}
[data-testid="stMetricLabel"] { color: #66758A !important; }
[data-testid="stMetricValue"] { color: #173F70 !important; font-size: 30px; font-weight: 700; }
hr { border-color: #E1E8F0; }
</style>
""", unsafe_allow_html=True)

df = pd.read_csv("Data/Customer_Churn.csv")

NAVY = "#173F70"
BLUE = "#3D83C6"
CORAL = "#E87575"
CHURN_COLORS = {"No": BLUE, "Yes": CORAL}
PAYMENT_COLORS = ["#245B91", "#438AC5", "#78ACD8", "#B1CDE5"]

def format_chart(fig, height=370):
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Arial", size=12, color="#34445A"),
        title=dict(font=dict(size=17, color=NAVY), x=0.03, xanchor="left"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=35, r=25, t=65, b=45),
        legend=dict(
            title_text="", orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1, font=dict(size=11, color="#526176")
        )
    )
    fig.update_xaxes(
        title_font=dict(size=12, color="#526176"),
        tickfont=dict(size=11, color="#526176"),
        showgrid=False, zeroline=False, linecolor="#DCE4ED"
    )
    fig.update_yaxes(
        title_font=dict(size=12, color="#526176"),
        tickfont=dict(size=11, color="#526176"),
        gridcolor="#EDF1F5", zeroline=False, linecolor="#DCE4ED"
    )
    return fig

# Header
st.title("Customer Churn Analytics")
st.markdown(
    '<p class="subtitle">A data-driven overview of customer retention and churn behaviour</p>',
    unsafe_allow_html=True
)

# KPI cards
total_customers = len(df)
churned = (df["Churn"] == "Yes").sum()
retained = (df["Churn"] == "No").sum()
churn_rate = (churned / total_customers * 100) if total_customers else 0

st.markdown("### Customer Overview")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{total_customers:,}")
k2.metric("Churned Customers", f"{churned:,}")
k3.metric("Retained Customers", f"{retained:,}")
k4.metric("Churn Rate", f"{churn_rate:.1f}%")

st.markdown("---")
st.markdown("### Churn Overview")

# 1. Churn distribution donut
churn_data = df["Churn"].value_counts().rename_axis("Churn Status").reset_index(name="Customers")
fig1 = px.pie(
    churn_data, names="Churn Status", values="Customers", hole=0.62,
    title="Retained vs Churned Customers", color="Churn Status",
    color_discrete_map=CHURN_COLORS
)
fig1.update_traces(
    textposition="inside", textinfo="percent+label",
    textfont=dict(size=12, color="#FFFFFF"),
    marker=dict(line=dict(color="#FFFFFF", width=3))
)
fig1 = format_chart(fig1)

# 2. Gender grouped bar
gender_data = df.groupby(["gender", "Churn"]).size().reset_index(name="Customers")
fig2 = px.bar(
    gender_data, x="gender", y="Customers", color="Churn", barmode="group",
    title="Gender-wise Customer Churn", color_discrete_map=CHURN_COLORS,
    category_orders={"Churn": ["No", "Yes"]}
)
fig2 = format_chart(fig2)

c1, c2 = st.columns(2, gap="large")
with c1:
    st.plotly_chart(fig1, use_container_width=True)
with c2:
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.markdown("### Customer Behaviour")

# 3. Contract horizontal bar
contract_data = df.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
fig3 = px.bar(
    contract_data, x="Customers", y="Contract", color="Churn",
    barmode="group", orientation="h", title="Contract Type and Customer Churn",
    color_discrete_map=CHURN_COLORS, category_orders={"Churn": ["No", "Yes"]}
)
fig3.update_layout(yaxis=dict(categoryorder="total ascending"))
fig3 = format_chart(fig3)

# 4. Tenure histogram
fig4 = px.histogram(
    df, x="tenure", color="Churn", nbins=30, barmode="overlay",
    opacity=0.78, title="Customer Tenure Distribution",
    color_discrete_map=CHURN_COLORS, category_orders={"Churn": ["No", "Yes"]}
)
fig4.update_layout(bargap=0.06)
fig4 = format_chart(fig4)

c3, c4 = st.columns(2, gap="large")
with c3:
    st.plotly_chart(fig3, use_container_width=True)
with c4:
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("---")
st.markdown("### Charges and Payment Analysis")

# 5. Monthly charges box plot
fig5 = px.box(
    df, x="Churn", y="MonthlyCharges", color="Churn",
    title="Monthly Charges by Churn Status",
    color_discrete_map=CHURN_COLORS, category_orders={"Churn": ["No", "Yes"]}
)
fig5.update_traces(marker=dict(size=3), line=dict(width=2))
fig5.update_layout(showlegend=False)
fig5 = format_chart(fig5)

# 6. Payment method donut
payment_data = df["PaymentMethod"].value_counts().rename_axis("Payment Method").reset_index(name="Customers")
fig6 = px.pie(
    payment_data, names="Payment Method", values="Customers", hole=0.62,
    title="Customer Distribution by Payment Method",
    color_discrete_sequence=PAYMENT_COLORS
)
fig6.update_traces(
    textposition="inside", textinfo="percent",
    textfont=dict(size=12, color="#FFFFFF"),
    marker=dict(line=dict(color="#FFFFFF", width=3))
)
fig6 = format_chart(fig6)

c5, c6 = st.columns(2, gap="large")
with c5:
    st.plotly_chart(fig5, use_container_width=True)
with c6:
    st.plotly_chart(fig6, use_container_width=True)

st.markdown("---")
st.caption("Customer Churn Analytics | MCA Academic Project")
