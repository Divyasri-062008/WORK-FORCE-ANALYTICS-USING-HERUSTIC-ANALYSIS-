import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from textblob import TextBlob
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
import shap

# --- PAGE CONFIG ---
st.set_page_config(page_title="HR Analytics Pro", layout="wide", initial_sidebar_state="expanded")

# --- LOGIN MODULE ---
def login_page():
    st.markdown("""
        <style>
        .login-box {
            text:"🔐 HR Portal Login";
            background-color: #000000;
            padding: 2rem;
            border-radius: 15px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.1);
            border: 1px solid #e2e8f0;
        }
        </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<div class="login-box">', unsafe_allow_html=True)
        st.image("https://cdn-icons-png.flaticon.com/512/912/912214.png", width=100)
        st.title("🔐 HR Portal Login")
        
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if st.button("Access Dashboard"):
            if username == "admin" and password == "hr2025":
                st.session_state.logged_in = True
                st.success("Login Successful!")
                st.rerun()
            else:
                st.error("Invalid Username or Password")
        st.markdown('</div>', unsafe_allow_html=True)

# Initialize login state
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

# --- APP ROUTING ---
if not st.session_state.logged_in:
    login_page()
else:
    # --- MODERN UI CSS ---
    st.markdown("""
        <style>
        .main { background-color: #f8f9fa; }
        .stMetric { background-color: #ffffff; padding: 15px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
        div[data-testid="stExpander"] { border: none !important; box-shadow: 0 2px 4px rgba(0,0,0,0.05); background: voilet; border-radius: 10px; }
        .stButton>button { border-radius: 8px; width: 100%; transition: all 0.3s; }
        .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 4px 8px rgba(0,0,0,0.1); }
        h1, h2, h3 { color: #1e293b; font-family: 'Inter', sans-serif; }

        [data-testid="stMetricLabel"] p { color: #000000 !important; font-weight: bold !important; }
        [data-testid="stMetricValue"] div { color: #000000 !important; font-weight: bold !important; }
        [data-testid="stExpander"] summary p { color: #FFFFFF !important; font-weight: bold !important; }
        [data-testid="stExpander"] summary svg { fill: #000000 !important; }
        </style>
        """, unsafe_allow_html=True)

    # --- Logout Button in Sidebar ---
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    # --- 1. DATA ENGINE ---
    def get_mock_data():
        data = {
            "satisfaction_level": [0.38, 0.80, 0.11, 0.72, 0.90, 0.41, 0.75, 0.20, 0.95, 0.55],
            "last_evaluation": [0.53, 0.86, 0.88, 0.87, 0.95, 0.50, 0.80, 0.45, 0.99, 0.60],
            "number_project": [2, 5, 7, 5, 4, 2, 4, 2, 5, 3],
            "average_montly_hours": [157, 262, 272, 223, 200, 153, 240, 140, 210, 180],
            "time_spend_company": [3, 6, 4, 5, 3, 3, 4, 2, 10, 3],
            "Work_accident": [0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
            "left": [1, 1, 1, 0, 0, 1, 0, 1, 0, 0],
            "promotion_last_5years": [0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
            "Department": ["sales", "technical", "IT", "sales", "management", "support", "technical", "HR", "management", "sales"],
            "salary": ["low", "medium", "medium", "low", "high", "low", "medium", "low", "high", "medium"],
            "skills": ["Negotiation,CRM", "Python,System Design", "Hardware,Networking", "CRM,Negotiation", "Strategy,Leadership", "Communication,Ticketing", "Python,SQL", "Recruiting,Compliance", "Leadership,Budgeting", "Negotiation,PowerPoint"]
        }
        return pd.DataFrame(data)

    def preprocess_data(df):
        df_processed = df.copy()
        if 'Employee_ID' not in df_processed.columns:
            df_processed['Employee_ID'] = ['EMP_' + str(i).zfill(4) for i in range(1, len(df_processed) + 1)]
        salary_map = {'low': 1, 'medium': 2, 'high': 3}
        df_processed['salary_num'] = df_processed['salary'].str.lower().map(salary_map).fillna(1)
        if 'skills' not in df_processed.columns:
            df_processed['skills'] = "General"
        return df_processed

    # --- 2. SESSION STATE ---
    if 'main_df' not in st.session_state:
        st.session_state.main_df = preprocess_data(get_mock_data())

    # --- 3. SIDEBAR ---
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/912/912214.png", width=80)
        st.title("HR Portal Pro")
        st.markdown("---")
        
        uploaded_file = st.file_uploader("📂 Import CSV Records", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                st.session_state.main_df = preprocess_data(raw_df)
                st.success("Database Updated!")
            except Exception as e:
                st.error(f"Error: {e}")

        with st.expander("👤 Quick Add Employee"):
            with st.form("add_emp", clear_on_submit=True):
                f_dept = st.selectbox("Dept", ["sales", "technical", "support", "IT", "management", "HR", "accounting"])
                f_sal = st.selectbox("Salary", ["low", "medium", "high"])
                f_sat = st.slider("Satisfaction", 0.0, 1.0, 0.5)
                f_eval = st.slider("Evaluation", 0.0, 1.0, 0.5)
                f_hrs = st.number_input("Monthly Hours", 90, 310, 160)
                f_tenure = st.number_input("Years at Co", 1, 15, 3)
                f_skills = st.text_input("Skills (comma separated)", "Excel")
                if st.form_submit_button("Add to Database"):
                    new_data = {
                        "satisfaction_level": f_sat, "last_evaluation": f_eval, "number_project": 2,
                        "average_montly_hours": f_hrs, "time_spend_company": f_tenure, "Work_accident": 0,
                        "left": 0, "promotion_last_5years": 0, "Department": f_dept, "salary": f_sal, "skills": f_skills
                    }
                    temp_df = pd.concat([st.session_state.main_df, pd.DataFrame([new_data])], ignore_index=True)
                    st.session_state.main_df = preprocess_data(temp_df)
                    st.toast("Record Added!", icon="🎉")

        menu = st.radio("Navigation", ["Dashboard & Visuals", "Attrition Prediction", "Skill Gap Analysis","Sentiment Analysis", "Future Hiring Forecast", "Data View"], label_visibility="collapsed")

    df = st.session_state.main_df

    # --- 4. ML MODELING ---
    features = ['satisfaction_level', 'last_evaluation', 'number_project', 'average_montly_hours', 'time_spend_company', 'salary_num', 'Work_accident', 'promotion_last_5years']
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    X = df[features]
    y = df['left']
    model.fit(X, y)
    df['Attrition_Risk_Score'] = model.predict_proba(X)[:, 1] * 100

    # --- 5. DASHBOARD & VISUALS ---
    if menu == "Dashboard & Visuals":
        st.markdown("## 📊 Workforce Intelligence Overview")
        
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Headcount", len(df), "Active")
        k2.metric("Overall Attrition", f"{df['left'].mean() * 100:.1f}%", "-2.4%", delta_color="inverse")
        k3.metric("Avg Satisfaction", f"{df['satisfaction_level'].mean():.2f}", "+0.05")
        k4.metric("Risk Watchlist", len(df[df['Attrition_Risk_Score'] > 70]), "Immediate Action")

        st.markdown("---")
        
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            with st.container(border=True):
                st.markdown("**💰 Salary Distribution**")
                fig_pie = px.pie(df, names='salary', hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
                fig_pie.update_layout(margin=dict(t=0, b=0, l=0, r=0), showlegend=False)
                st.plotly_chart(fig_pie, use_container_width=True)
            
        with c2:
            with st.container(border=True):
                st.markdown("**🏢 Dept Headcount**")
                dept_cnt = df['Department'].value_counts().reset_index()
                fig_bar = px.bar(dept_cnt, x='Department', y='count', color='count', color_continuous_scale='Blues')
                fig_bar.update_layout(margin=dict(t=0, b=0, l=0, r=0), coloraxis_showscale=False)
                st.plotly_chart(fig_bar, use_container_width=True)
            
        with c3:
            with st.container(border=True):
                st.markdown("**⚠️ Risk Breakdown**")
                df['Risk_Level'] = pd.cut(df['Attrition_Risk_Score'], bins=[0, 40, 70, 100], labels=['Low', 'Medium', 'High'])
                fig_donut = px.pie(df, names='Risk_Level', hole=0.6, color='Risk_Level',
                                   color_discrete_map={'Low':'#2eb872', 'Medium':'#f7941d', 'High':'#e74c3c'})
                fig_donut.update_layout(margin=dict(t=0, b=0, l=0, r=0), showlegend=True)
                st.plotly_chart(fig_donut, use_container_width=True)

        c4, c5 = st.columns([1.2, 0.8])
        with c4:
            with st.container(border=True):
                st.markdown("**🔥 Heatmap: Feature Correlation**")
                corr = df[features + ['left']].corr()
                fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale='RdBu_r')
                st.plotly_chart(fig_corr, use_container_width=True)
        with c5:
            with st.container(border=True):
                st.markdown("**🌳 Org Sunburst**")
                st.plotly_chart(px.sunburst(df, path=['Department', 'salary']), use_container_width=True)
            # --- NEW: SUCCESSION PLANNING GRID ---
        st.markdown("---")
        with st.container(border=True):
            st.markdown("### 🎯 Succession Planning (Performance vs. Attrition Risk)")
            st.write("This grid helps identify high-performers who are at risk of leaving.")
            
            fig_9box = px.scatter(
                df, 
                x="last_evaluation", 
                y="Attrition_Risk_Score",
                color="Department",
                size="time_spend_company",
                hover_data=['Employee_ID', 'salary'],
                labels={"last_evaluation": "Performance Score", "Attrition_Risk_Score": "Risk of Leaving (%)"}
            )
            # Add a 'Danger Zone' highlight for High Performance/High Risk
            fig_9box.add_vrect(x0=0.7, x1=1.0, fillcolor="red", opacity=0.1, layer="below", annotation_text="Danger Zone: Top Talent at Risk")
            st.plotly_chart(fig_9box, use_container_width=True)
    # --- 6. ATTRITION PREDICTION ---
    elif menu == "Attrition Prediction":
        st.markdown("## 🤖 AI Retention Engine")
        
        def style_risk(val):
            color = '#e74c3c' if val > 70 else '#f39c12' if val > 40 else '#27ae60'
            return f'background-color: {color}; color: white; font-weight: bold; border-radius: 5px'

        tab1, tab2, tab3 = st.tabs(["📋 Risk Leaderboard", "👤 Employee Deep-Dive", "📊 Peer Benchmarking"])
        with tab1:
            risk_df = df[['Employee_ID', 'Department', 'satisfaction_level', 'Attrition_Risk_Score']].sort_values(by='Attrition_Risk_Score', ascending=False)
            st.dataframe(risk_df.style.map(style_risk, subset=['Attrition_Risk_Score']), use_container_width=True)
        
        with tab2:
            emp_search = st.selectbox("Select Employee to Profile", df['Employee_ID'] + " - " + df['Department'])
            emp_id = emp_search.split(" - ")[0]
            rec = df[df['Employee_ID'] == emp_id].iloc[0]
            
            col_left, col_right = st.columns([1, 2])
            with col_left:
                st.metric("Risk Score", f"{rec['Attrition_Risk_Score']:.1f}%")
                if rec['Attrition_Risk_Score'] > 70:
                    st.error("HIGH RISK: Schedule 1-on-1")
                else:
                    st.success("Stable: Low turnover risk")
            with col_right:
                st.progress(rec['satisfaction_level'], text=f"Satisfaction Level: {rec['satisfaction_level']*100:.0f}%")
                st.progress(rec['last_evaluation'], text=f"Evaluation Score: {rec['last_evaluation']*100:.0f}%")
            # --- NEW: HR STRATEGY RECOMMENDATION ---
            st.markdown("### 💡 HR Strategy Recommendation")
            if rec['Attrition_Risk_Score'] > 50:
                if rec['average_montly_hours'] > 240:
                    st.warning("🚨 **Burnout Alert:** Workload exceeds 240hrs/mo. Recommend immediate workload redistribution.")
                elif rec['satisfaction_level'] < 0.4:
                    st.info("💬 **Engagement Alert:** Low satisfaction detected. Recommend a 'Stay Interview' this week.")
                elif rec['time_spend_company'] > 4 and rec['promotion_last_5years'] == 0:
                    st.error("📈 **Career Stagnation:** Long tenure without promotion. Review for leadership track.")
            else:
                st.success("✅ **Stability:** Employee metrics are healthy. Maintain current engagement.")
        with tab3:
            st.subheader("📊 Peer-to-Peer Benchmarking")
            bench_search = st.selectbox("Select Employee to Benchmark", df['Employee_ID'] + " - " + df['Department'], key="bench_search")
            bench_id = bench_search.split(" - ")[0]
            rec_b = df[df['Employee_ID'] == bench_id].iloc[0]
            st.caption(f"Comparing {rec_b['Employee_ID']} against the {rec_b['Department']} Department average.")

            dept_avg = df[df['Department'] == rec_b['Department']][['satisfaction_level', 'last_evaluation', 'average_montly_hours']].mean()
            categories = ['Satisfaction', 'Evaluation', 'Workload (Hours)']
            individual_stats = [rec_b['satisfaction_level'], rec_b['last_evaluation'], rec_b['average_montly_hours']/310]
            department_stats = [dept_avg['satisfaction_level'], dept_avg['last_evaluation'], dept_avg['average_montly_hours']/310]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(r=individual_stats, theta=categories, fill='toself', name=f"Employee: {rec_b['Employee_ID']}", line_color='#1e293b'))
            fig_radar.add_trace(go.Scatterpolar(r=department_stats, theta=categories, fill='toself', name=f"{rec_b['Department']} Avg", line_color='#e74c3c'))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True, margin=dict(t=30, b=30, l=30, r=30))
            st.plotly_chart(fig_radar, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                if rec_b['satisfaction_level'] < dept_avg['satisfaction_level']:
                    st.warning("⚠️ Sentiment Alert: This employee is less satisfied than the department average.")
                else:
                    st.success("✅ Sentiment: Above department average.")
            with c2:
                if rec_b['average_montly_hours'] > dept_avg['average_montly_hours']:
                    st.info("💡 High Potential/Burnout Risk: Working more hours than peers.")
                else:
                    st.success("✅ Workload: Balanced relative to peers.")

    # --- 7. FUTURE HIRING FORECAST ---
    elif menu == "Future Hiring Forecast":
        st.markdown("## 📅 3-Year Hiring & Demand Projection")
        st.info("Using Linear Trend Forecasting to predict future headcount based on current growth velocity.")
        periods_past = 36
        np.random.seed(42)
        history_x = np.arange(periods_past).reshape(-1, 1)
        history_y = (len(df) * 0.7) + (history_x.flatten() * 0.9) + np.random.randint(-2, 5, size=periods_past)
        reg_model = LinearRegression().fit(history_x, history_y)
        future_x = np.arange(periods_past, periods_past + 36).reshape(-1, 1)
        forecast = reg_model.predict(future_x)
        labels = [f"M-{i}" for i in range(periods_past, 0, -1)] + [f"Year +{i}" for i in [1,2,3] for _ in range(12)]
        
        fig_hire = go.Figure()
        fig_hire.add_trace(go.Scatter(x=labels[:periods_past], y=history_y, name="Historical Headcount", line=dict(color="#ced63b", width=3)))
        fig_hire.add_trace(go.Scatter(x=labels[periods_past-1:], y=np.concatenate([[history_y[-1]], forecast]), name="Linear Trend Projection", line=dict(dash='dash', color='#e74c3c', width=3)))
        fig_hire.update_layout(title="Staffing Demand Projection (36 Months Outlook)", xaxis_title="Timeline", yaxis_title="Required Headcount", template="plotly_white")
        st.plotly_chart(fig_hire, use_container_width=True)

        growth_total = ((forecast[-1] - history_y[-1]) / history_y[-1]) * 100
        st.columns(3)[0].metric("Current Headcount", int(history_y[-1]))
        st.columns(3)[1].metric("Projected 3Y Growth", f"+{growth_total:.1f}%")
        st.columns(3)[2].metric("Target Headcount (Year 3)", int(forecast[-1]))
        # --- NEW: STRATEGIC BUDGET PLANNING ---
        # --- NEW: STRATEGIC BUDGET PLANNING (RUPEES) ---
        st.markdown("---")
        st.markdown("### 💰 Strategic Budget Planning")
        col_b1, col_b2 = st.columns([1, 2])
        
        with col_b1:
            # Default value set to ₹50,000 as a standard baseline
            avg_cost_per_hire = st.number_input("Avg. Cost per Hire (₹)", value=50000, step=5000)
        
        new_roles = int(forecast[-1] - history_y[-1])
        total_budget = new_roles * avg_cost_per_hire
        
        with col_b2:
            # Displaying metric with the Rupee symbol and Indian comma formatting
            st.metric("Required Recruitment Budget (3Y)", f"₹{total_budget:,}")
            st.caption(f"Based on hiring {new_roles} new employees at ₹{avg_cost_per_hire:,} each.")

    # --- 8. SKILL GAP ANALYSIS ---
    elif menu == "Skill Gap Analysis":
        st.markdown("## 🧠 Talent Development Hub")
        emp_list = df['Employee_ID'] + " - " + df['Department']
        selected = st.selectbox("Select Talent to Analyze", emp_list)
        selected_id = selected.split(" - ")[0]
        record = df[df['Employee_ID'] == selected_id].iloc[0]
        current_skills = set([s.strip() for s in str(record['skills']).split(',') if s.strip()])   
        role_requirements = {
            "sales": {"Negotiation", "CRM", "Communication", "Closing"},
            "technical": {"Python", "System Design", "Troubleshooting"},
            "support": {"Communication", "Ticketing", "Empathy"},
            "IT": {"Networking", "Hardware", "Security"},
            "product_mng": {"Agile", "Roadmapping", "Analytics"},
            "marketing": {"SEO", "Content", "Social Media"},
            "RandD": {"Research", "Data Analysis", "Prototyping"},
            "accounting": {"Excel", "Bookkeeping", "Tax Law"},
            "hr": {"Recruiting", "Compliance", "Communication"},
            "management": {"Leadership", "Strategy", "Budgeting"}
        }    
        required = role_requirements.get(record['Department'], {"Communication"})
        missing = required - current_skills
        match_pct = len(current_skills.intersection(required)) / len(required) if len(required) > 0 else 0    
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.subheader(f"Profile: {record['Department']}")
                st.progress(match_pct, text=f"Core Competency Match: {match_pct*100:.0f}%")        
                st.markdown("**Current Skillset:**")
                for s in current_skills: st.write(f"✅ {s}")            
        with c2:
            with st.container(border=True):
                st.subheader("Actionable Gaps")
                if missing:
                    for m in missing:
                        st.warning(f"Gap: {m}")
                        st.caption(f"Suggested: Enroll in 'Mastering {m}' module")
                else:
                    st.balloons()
                    st.success("Candidate meets all role benchmarks.")

    # --- 9. DATA VIEW ---
    elif menu == "Data View":
        st.markdown("## 📁 Master Records")
        with st.container(border=True):
            st.dataframe(df, use_container_width=True)
        st.download_button("📥 Download Master Export", df.to_csv(index=False), "hr_export_master.csv", use_container_width=True)
    # --- 8. SENTIMENT ANALYSIS (NLP) ---
    elif menu == "Sentiment Analysis":
        st.markdown("## 💬 Employee Sentiment Analysis")
        st.info("Analyze qualitative feedback from exit interviews or internal surveys using NLP.")
        
        feedback = st.text_area("Paste Employee Feedback / Survey Comments here:", height=200)
        
        if st.button("Analyze Sentiment"):
            if feedback:
                # TextBlob processes the text
                blob = TextBlob(feedback)
                score = blob.sentiment.polarity 
                
                # Visual Gauge or indicator
                st.markdown(f"### Sentiment Polarity Score: **{score:.2f}**")
                
                # logic for Displaying Results
                if score > 0.1:
                    st.success("🌟 **Positive Sentiment Detected**")
                    st.write("The feedback suggests a healthy work environment. Key themes likely include support, growth, and satisfaction.")
                elif score < -0.1:
                    st.error("⚠️ **Negative Sentiment Detected**")
                    st.write("Action Required: Negative feedback indicates high attrition risk. Focus on management styles or workload issues.")
                else:
                    st.warning("😐 **Neutral Sentiment**")
                    st.write("The feedback is balanced or lacks strong emotional indicators.")
            else:
                st.info("Please enter text to analyze.")