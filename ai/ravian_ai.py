from fastapi import FastAPI, WebSocket, HTTPException, APIRouter, Body , WebSocketDisconnect
from fastapi.responses import JSONResponse
import asyncio
from threading import Thread
from queue import Queue
import pandas as pd

import autogen
from autogen.coding import LocalCommandLineCodeExecutor
from autogen.agentchat.agent import Agent
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
import os



def new_print_received_message(self,message,sender):
    print(f"PATCHED {sender.name}: {message}")
    # websocket.send_text(f"PATCHED {sender.name}: {message}")

GroupChatManager._print_received_message = new_print_received_message
# Thread-safe queue for message handling
config_file = os.path.join(os.path.abspath("."),"config_list.json")

# Initialize agents and group chat here (similar to previous examples)
config_list = autogen.config_list_from_json(config_file)
file_path = r"C:\Users\SuryaPratapSinghRath\Downloads\MyDocs\Restructured\ravian-mvp-backend\cars.csv"  # Replace with your data file path

files_location = r"C:\Users\DT\Desktop\office\ravian-mvp-backend-main\ravian_files"

llm_config = {
    "timeout": 600,
    "cache_seed": 42,
    "config_list": config_list,
    "temperature": 0.15,
}

input_future = None

queue = Queue() 



class MyConversableAgent(autogen.ConversableAgent):

    async def a_get_human_input(self, prompt: str) -> str:
        global input_future
        print('AGET!!!!!!')
        if input_future is None or input_future.done():
            input_future = asyncio.Future()
        await input_future
        input_value = input_future.result()
        input_future = None
        return input_value


class DataAgent(AssistantAgent):
    def __init__(self, name, file_path, **kwargs):
        super().__init__(name=name, **kwargs)
        self.file_path = file_path
        self.data = None

    def load_data(self):
        if self.file_path.endswith(".csv"):
            self.data = pd.read_csv(self.file_path)
            self.head = self.data.head().to_string()
            self.columns = list(self.data.columns)
            self.info = self.data.info()
            self.describe = self.data.describe().to_string()
            self.a_initiate_chat(
                groupchat.agent_by_name("Planner"),
                message=f"""Here are the data summaries:
                **Head:**
                {self.head}
                **Columns:**
                {self.columns}
                **Info:**
                {self.info}
                **Describe:**
                {self.describe}
                """
            )
        elif self.file_path.endswith(".json"):
            import json
            with open(self.file_path, 'r') as f:
                self.data = json.load(f)
        else:
            raise ValueError(f"Unsupported file type: {self.file_path}")

    def answer_question(self, question):
        if self.data is None:
            self.load_data()
        if isinstance(self.data, pd.DataFrame):
            try:
                return content_str(self.data.query(question))
            except Exception as e:
                return f"Error executing query: {e}"
        else:
            return "I'm still learning how to answer questions about this data type."


class PlannerAgent(AssistantAgent):
    def __init__(self, name, llm_config, **kwargs):
        super().__init__(name=name, llm_config=llm_config, **kwargs)
        self.data_head = None
        self.columns = None
        self.data_info = None
        self.data_describe = None
        self.unique_values = None

    def store_data_summary(self, head, columns, info, describe, unique_values):
        self.data_head = head
        self.columns = columns
        self.data_info = info
        self.data_describe = describe
        self.unique_values = unique_values

    def receive_message(self, message):
        if "Here are the data summaries" in message["content"]:
            head_pattern = re.compile(
                r"\*\*Head:\*\*\n(.*?)\n\*\*Columns:\*\*", re.DOTALL)
            columns_pattern = re.compile(
                r"\*\*Columns:\*\*\n(.*?)\n\*\*Info:\*\*", re.DOTALL)
            info_pattern = re.compile(
                r"\*\*Info:\*\*\n(.*?)\n\*\*Describe:\*\*", re.DOTALL)
            describe_pattern = re.compile(
                r"\*\*Describe:\*\*\n(.*?)\n\*\*Unique Values:\*\*", re.DOTALL)
            unique_values_pattern = re.compile(
                r"\*\*Unique Values:\*\*\n(.*?)$", re.DOTALL)

            head_match = head_pattern.search(message["content"])
            columns_match = columns_pattern.search(message["content"])
            info_match = info_pattern.search(message["content"])
            describe_match = describe_pattern.search(message["content"])
            unique_values_match = unique_values_pattern.search(
                message["content"])

            head = head_match.group(1) if head_match else ""
            columns = columns_match.group(1) if columns_match else ""
            info = info_match.group(1) if info_match else ""
            describe = describe_match.group(1) if describe_match else ""
            unique_values = unique_values_match.group(
                1) if unique_values_match else ""

            self.store_data_summary(
                head, columns, info, describe, unique_values)
        else:
            pass


planner = PlannerAgent(
    name="Planner",
    llm_config=llm_config,
    system_message=f"""You are a Planner Agent. Your job is to understand user requests related to data analysis and create a step-by-step plan to achieve the desired outcome. 
    Always read the data from the location provided.
    The Step by step plan should be exhaustive and would have all the steps which would be needed to solve the problem. If possible try to write an alternative approach to the problem and let other agents decide how they want to solve it.
    Your plan should involve the following agents:
    - DataAgent: To interact with the data
    - ColumnAnalyzer: To analyze the columns of the data, you need this every time you will solve any problem
    - DataSummary: To provide summaries of the data, you can ask for data summary if you face any error from code executor 
    - CodeWriter: To generate code for analysis
    - CodeExecutor: To execute the generated code
    - Debugger: To handle and correct any code errors
    
    Clearly indicate which agent should be responsible for each step. 
    Consider the type of analysis requested (basic, analytics, forecasting, AI/ML) and plan accordingly.
    Always save the files in this location => {files_location}
    """
)

column_analyzer = AssistantAgent(
    name="ColumnAnalyzer",
    llm_config=llm_config,
    system_message="""You are a ColumnAnalyzer Agent. You receive instructions from the Planner and analyze the columns of the data provided by the DataAgent.
    - Identify the data type of each column.
    - Identify the name of each column and what is the meaning of the name of these columns
    - Determine if there are any missing values and their percentage, only do this when asked by planner
    - Identify potential outliers or unusual values, only do this when asked by planner
    - Suggest transformations or cleaning steps if needed.
    - Suggest various strategies to solve a given problem by planner, always do this
    """
)

data_summary = AssistantAgent(
    name="DataSummary",
    llm_config=llm_config,
    system_message="""You are a DataSummary Agent. You receive instructions from the Planner and provide summaries of the data using `df.info()`, `df.describe()`, and other relevant methods.
    - Report the overall shape of the data (number of rows and columns).
    - Provide a summary of the data types of each column.
    - Show descriptive statistics (count, mean, std, min, max, percentiles) for numerical columns.
    - Identify any potential issues or insights based on the summaries.
    """
)

code_writer = AssistantAgent(
    name="CodeWriter",
    llm_config=llm_config,
    system_message=f"""You are a CodeWriter Agent. You receive instructions from the Planner and generate code to perform data analysis tasks.
    - The code should be functional and complete.
    - Specify the programming language (e.g., Python) using code blocks (```python ... ```).
    - Include necessary imports and handle potential errors gracefully.
    - Use appropriate libraries based on the task (pandas for general analysis, scikit-learn for ML, etc.).
    Always save the files in this location => {files_location}

    """
)

code_executor = UserProxyAgent(
    name="CodeExecutor",
    human_input_mode="NEVER",
    code_execution_config={
        "executor": LocalCommandLineCodeExecutor(work_dir="coding"),
    },
    llm_config=llm_config,
    system_message=f"You are the CodeExecutor Agent. Execute the code provided by the CodeWriter and report back the results or errors. Do not show the plot with plt.show always save the plot with 'plt.save'. Always save the files in this location => {files_location}"
)

debugger = AssistantAgent(
    name="Debugger",
    llm_config=llm_config,
    system_message="""You are a Debugger Agent. Your role is to analyze code errors reported by the CodeExecutor, suggest fixes to the CodeWriter, and verify if the fixes resolve the issues.  
    - Clearly identify the error, its location, and possible causes.
    - Suggest specific code modifications to the CodeWriter.
    """
)

user_proxy = MyConversableAgent(
    name="System",
    code_execution_config=False,
    is_termination_msg=lambda msg: "Terminate" in msg["content"],
    human_input_mode="NEVER"
)


def custom_speaker_selection_func(last_speaker: Agent, groupchat: GroupChat):
    messages = groupchat.messages
    # file_path_provided = any("file path" in msg["content"].lower() for msg in messages)
    file_path_provided = True

    if len(messages) <= 1:
        return user_proxy
    if last_speaker is user_proxy:
        if file_path_provided:
            return groupchat.agent_by_name("DataAgent")
        else:
            return user_proxy
    elif last_speaker is data_agent:
        return planner
    elif last_speaker is planner:
        if "DataAgent load the data" in messages[-1]["content"]:
            return groupchat.agent_by_name("DataAgent")
        else:
            return code_writer
    elif last_speaker is code_writer:
        return code_executor
    elif last_speaker is code_executor:
        if "exitcode: 1" in messages[-1]["content"]:
            return debugger
        else:
            return user_proxy
    elif last_speaker is debugger:
        return code_writer
    else:
        return user_proxy


data_agent = DataAgent(
    name="DataAgent", file_path=file_path, llm_config=llm_config)

groupchat = GroupChat(
    agents=[user_proxy, planner, data_agent, column_analyzer,
            data_summary, code_writer, code_executor, debugger],
    messages=[],
    max_round=500,
    speaker_selection_method=custom_speaker_selection_func,
    enable_clear_history=True,
)
manager = GroupChatManager(groupchat=groupchat, llm_config=llm_config)

avatar = {
    user_proxy.name: "👨‍💼",
    planner.name: "👩‍💻",
    code_writer.name: "👩‍🔬",
    code_executor.name: "📝",
    debugger.name: "🛠",
    data_agent.name: "🗃️"
}


def print_messages(recipient, messages, sender, config):
    print(
        f"Messages from: {sender.name} sent to: {recipient.name} | num messages: {len(messages)} | message: {messages[-1]}")
    content = messages[-1]['content']
    queue.put(content)
    # return False, None
    return False,None



user_proxy.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages,
    config={"callback": None},
)

planner.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages,
    config={"callback": None},
)

column_analyzer.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages,
    config={"callback": None},
)

data_summary.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages,
    config={"callback": None},
)

code_writer.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages,
    config={"callback": None},
)

code_executor.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages,
    config={"callback": None},
)

debugger.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages,
    config={"callback": None},
)
