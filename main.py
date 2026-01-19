import streamlit as st
import pandas as pd
from transformers import pipeline

# ---------------------------------------------------------
# 1. ENHANCED AI LOGIC
# ---------------------------------------------------------
@st.cache_resource
def load_summarizer():
    # Using flan-t5-large as per your source
    # This might take a moment to download on the first run
    return pipeline(
        task="text2text-generation",
        model="google/flan-t5-large"
    )

def summarize_text(pipe, row):
    """Creates a specific prompt to prevent repetitive loops."""
    # Ensure text is a string to avoid 'float' attribute errors
    text = str(row.get("notes", "")).strip()
    interests = row.get("interests", "general sightseeing")
    
    # If notes are empty or just whitespace
    if not text or text.lower() == "nan":
        return f"A trip focused on {interests}."

    # Constructing a prompt for the T5 model
    prompt = f"Summarize these travel preferences into one concise sentence: {text}"
    
    result = pipe(
        prompt,
        max_length=50,
        min_length=10,
        do_sample=True, 
        top_p=0.9,
        temperature=0.7
    )
    
    # Extract output safely
    output = result[0].get("summary_text", result[0].get("generated_text", ""))
    return output.strip()

# ---------------------------------------------------------
# 2. ENHANCED ITINERARY LOGIC
# ---------------------------------------------------------
def generate_itinerary(countries, days_str, interests_str):
    """Creates a varied itinerary by splitting interest tags."""
    try:
        # Extracts the number from strings like "5 days" or "7"
        total_days = int(str(days_str).split()[0])
    except (ValueError, IndexError):
        total_days = 3 # Default fallback
    
    # Split interests like "Museums, food, walking" into a list
    interest_list = [i.strip() for i in str(interests_str).split(',')]
    if not interest_list or interest_list == ['']:
        interest_list = ["exploration"]
    
    itinerary = []
    for day in range(1, total_days + 1):
        if day == 1:
            itinerary.append(f"🏁 **Day {day}**: Arrival in {countries}. Check-in and evening walk.")
        elif day == total_days:
            itinerary.append(f"✈️ **Day {day}**: Last minute shopping for souvenirs and departure.")
        else:
            # Rotate through specific interests so every day isn't the same
            daily_focus = interest_list[(day-2) % len(interest_list)]
            itinerary.append(f"📍 **Day {day}**: Deep dive into {countries}'s {daily_focus.lower()} scene.")
            
    return itinerary

# ---------------------------------------------------------
# 3. UI INTEGRATION
# ---------------------------------------------------------
def main():
    st.set_page_config(page_title="Custom Travel Planner", layout="wide", page_icon="🌍")
    st.title("🌍 Personalized Travel Assistant")
    st.markdown("Upload your travel CSV to generate AI-powered summaries and daily itineraries.")

    # Load model
    with st.spinner("Loading AI Model..."):
        pipe = load_summarizer()

    uploaded = st.file_uploader("Upload Travel CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        
        # Clean up: strip whitespace from headers and fill empty cells (NaN) with empty strings
        df.columns = [c.strip() for c in df.columns]
        df = df.fillna("") 

        # Display data preview
        with st.expander("📊 View Uploaded Data"):
            st.dataframe(df)

        # Iterate through each row in the CSV
        for index, row in df.iterrows():
            # Basic validation to ensure required columns exist
            required_cols = ["countries", "travel_dates", "interests", "notes"]
            if not all(col in df.columns for col in required_cols):
                st.error(f"Missing columns. Please ensure CSV has: {', '.join(required_cols)}")
                break

            st.divider()
            st.header(f"Trip {index + 1}: {row['countries']}")
            
            # 1. AI Summary Generation
            with st.spinner(f"Generating summary for {row['countries']}..."):
                summary = summarize_text(pipe, row)
            
            # 2. Itinerary Generation
            itinerary = generate_itinerary(row["countries"], row["travel_dates"], row["interests"])

            # 3. Display Results in Columns
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.subheader("📝 Traveler Profile")
                st.info(summary)
                st.write(f"**Main Interests:** {row['interests']}")
                st.write(f"**Duration:** {row['travel_dates']}")
            
            with col2:
                st.subheader("📅 Planned Schedule")
                for item in itinerary:
                    st.markdown(item)

if __name__ == "__main__":
    main()