import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import time

# Styling
st.set_page_config(page_title="Sleep Health AI", page_icon="🌙", layout="wide")

# API Base URL
API_URL = "http://localhost:8000"

def get_recommendation(prediction):
    recs = {
        "None": [
            "Maintain your current lifestyle!",
            "Keep exercising 30 mins daily.",
            "Maintain consistent sleep schedules."
        ],
        "Insomnia": [
            "Reduce caffeine intake after 2 PM.",
            "Practice digital detox 1 hour before bed.",
            "Try meditation or deep breathing exercises.",
            "Consider Cognitive Behavioral Therapy for Insomnia (CBT-I)."
        ],
        "Sleep Apnea": [
            "Consult a specialist for a sleep study (Polysomnography).",
            "Maintain a healthy weight.",
            "Avoid sleeping on your back.",
            "Check for signs of snoring or gasping during sleep."
        ]
    }
    return recs.get(prediction, ["Consult a doctor for specialized diagnosis."])

def get_risk_level(confidence):
    if confidence > 0.8: return "High Certainty", "red"
    if confidence > 0.6: return "Moderate Certainty", "orange"
    return "Low Certainty", "green"

# Sidebar
st.sidebar.title("🌙 Sleep Health AI")
st.sidebar.info("Predict sleep disorders using advanced ML based on lifestyle and health data.")

# Main Tabs
tab1, tab2, tab3 = st.tabs(["📝 Predict", "📊 Analytics", "📜 History"])

with tab1:
    st.header("Enter Your Health Data")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.slider("Age", 18, 90, 30)
            occupation = st.selectbox("Occupation", [
                "Software Engineer", "Doctor", "Sales Representative", "Teacher", 
                "Nurse", "Engineer", "Accountant", "Scientist", "Lawyer", 
                "Salesperson", "Manager"
            ])
            sleep_duration = st.slider("Sleep Duration (Hours)", 4.0, 10.0, 7.0)
            quality = st.slider("Quality of Sleep (1-10)", 1, 10, 7)
            
        with col2:
            activity = st.slider("Physical Activity Level (mins/day)", 0, 120, 30)
            stress = st.slider("Stress Level (1-10)", 1, 10, 5)
            bmi = st.selectbox("BMI Category", ["Normal", "Overweight", "Obese"])
            heart_rate = st.number_input("Heart Rate (BPM)", 60, 120, 72)
            steps = st.number_input("Daily Steps", 0, 20000, 5000)
            
        bp = st.text_input("Blood Pressure (e.g. 120/80)", "120/80")
        
        submit = st.form_submit_button("Predict Sleep Health")
        
    if submit:
        try:
            sys, dia = map(int, bp.split('/'))
            data = {
                "Gender": gender, "Age": age, "Occupation": occupation,
                "Sleep_Duration": sleep_duration, "Quality_of_Sleep": quality,
                "Physical_Activity_Level": activity, "Stress_Level": stress,
                "BMI_Category": bmi, "Heart_Rate": heart_rate, "Daily_Steps": steps,
                "Systolic": sys, "Diastolic": dia
            }
            
            with st.spinner("Analyzing data..."):
                try:
                    print(f"DEBUG: Sending data to API: {data}")
                    response = requests.post(f"{API_URL}/predict", json=data)
                    print(f"DEBUG: API Response Status: {response.status_code}")
                except Exception as req_err:
                    st.error(f"Connection Error: Is the backend running? ({str(req_err)})")
                    st.stop()
                
            if response.status_code == 200:
                result = response.json()
                pred = result['prediction']
                conf = result['confidence']
                risk, color = get_risk_level(conf)
                
                st.success(f"Prediction: **{pred}**")
                
                # Gauge Chart
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = conf * 100,
                    title = {'text': f"Confidence (%) - {risk}"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': color},
                        'steps': [
                            {'range': [0, 60], 'color': "lightgray"},
                            {'range': [60, 80], 'color': "gray"}
                        ],
                    }
                ))
                st.plotly_chart(fig)
                
                st.subheader("📋 Recommendations")
                for rec in get_recommendation(pred):
                    st.write(f"- {rec}")
            else:
                error_detail = response.json().get('detail', 'Unknown error')
                st.error(f"API Error ({response.status_code}): {error_detail}")
                print(f"DEBUG: API Error Detail: {response.text}")
        except Exception as e:
            st.error(f"Input Error: Please check your data format ({str(e)})")
            print(f"DEBUG: Frontend Exception: {str(e)}")

with tab2:
    st.header("🌙 Sleep Health Analytics Dashboard")
    
    try:
        # Fetch History Data
        hist_response = requests.get(f"{API_URL}/history")
        if hist_response.status_code == 200:
            history_data = hist_response.json()
            
            if not history_data:
                st.info("💡 **No data yet!** Please go to the 'Predict' tab and perform your first analysis to see trends.")
                st.stop()
            
            df_hist = pd.DataFrame(history_data)
            df_hist['timestamp'] = pd.to_datetime(df_hist['timestamp'])
            df_hist = df_hist.sort_values(by='timestamp')

            # --- Row 1: Key Performance Indicators ---
            st.subheader("📊 Summary Metrics")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            
            avg_duration = df_hist['sleep_duration'].mean()
            avg_quality = df_hist['quality_of_sleep'].mean()
            avg_heart = df_hist['heart_rate'].mean()
            avg_steps = df_hist['daily_steps'].mean()
            
            kpi1.metric("Avg Sleep Duration", f"{avg_duration:.1f} hrs", delta=None)
            kpi2.metric("Avg Sleep Quality", f"{avg_quality:.1f} / 10", delta=None)
            kpi3.metric("Avg Heart Rate", f"{avg_heart:.0f} BPM", delta=None)
            kpi4.metric("Avg Daily Steps", f"{avg_steps:.0f}", delta=None)
            
            st.divider()

            # --- Row 2: Trends & Biomarkers ---
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📈 Sleep Trends Over Time")
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(x=df_hist['timestamp'], y=df_hist['sleep_duration'], mode='lines+markers', name='Duration (Hrs)'))
                fig_trend.add_trace(go.Scatter(x=df_hist['timestamp'], y=df_hist['quality_of_sleep'], mode='lines+markers', name='Quality (1-10)'))
                fig_trend.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h"))
                st.plotly_chart(fig_trend, use_container_width=True)

            with col2:
                st.subheader("💓 Biomarker Highlights")
                fig_bio = go.Figure()
                fig_bio.add_trace(go.Scatter(x=df_hist['timestamp'], y=df_hist['heart_rate'], mode='lines+markers', name='Heart Rate', line=dict(color='red')))
                fig_bio.add_trace(go.Bar(x=df_hist['timestamp'], y=df_hist['daily_steps'], name='Daily Steps', marker=dict(color='lightblue'), opacity=0.6, yaxis='y2'))
                fig_bio.update_layout(
                    height=400, margin=dict(l=20, r=20, t=40, b=20),
                    yaxis2=dict(title="Steps", overlaying='y', side='right'),
                    legend=dict(orientation="h")
                )
                st.plotly_chart(fig_bio, use_container_width=True)

            # --- Row 3: Correlations & Distribution ---
            col3, col4 = st.columns(2)

            with col3:
                st.subheader("🧠 Stress & Sleep Correlation")
                fig_stress = go.Figure(data=go.Scatter(
                    x=df_hist['stress_level'], y=df_hist['quality_of_sleep'],
                    mode='markers', marker=dict(size=12, color=df_hist['stress_level'], colorscale='Viridis', showscale=True)
                ))
                fig_stress.update_layout(xaxis_title="Stress Level", yaxis_title="Sleep Quality", height=400)
                st.plotly_chart(fig_stress, use_container_width=True)

            with col4:
                st.subheader("🌍 Disorder Distribution")
                dist = df_hist['prediction'].value_counts()
                fig_pie = go.Figure(data=[go.Pie(labels=dist.index, values=dist.values, hole=.3)])
                fig_pie.update_layout(height=400)
                st.plotly_chart(fig_pie, use_container_width=True)

        else:
            st.error(f"Failed to fetch history for analytics ({hist_response.status_code})")
    except Exception as e:
        st.error(f"Error loading analytics: {str(e)}")


with tab3:
    st.header("Prediction History")
    try:
        hist_response = requests.get(f"{API_URL}/history")
        if hist_response.status_code == 200:
            history_data = hist_response.json()
            if history_data:
                df_hist = pd.DataFrame(history_data)
                # Align column names for display if needed
                st.dataframe(df_hist[['timestamp', 'prediction', 'confidence', 'age', 'stress_level']])
            else:
                st.write("No history found.")
        else:
            st.error(f"Failed to fetch history ({hist_response.status_code})")
    except Exception as e:
        st.error(f"Backend not reachable: {str(e)}")

