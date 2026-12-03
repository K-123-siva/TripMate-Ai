from backend import run_travel_agent

user_query=input("Enter your travel query: ")  
response=run_travel_agent(user_query,thread_id="test_user_123")
print("Response:", response["answer"])