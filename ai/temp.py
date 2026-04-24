# To install required packages:
# pip install pyautogen==0.2.9 panel==1.3.8
import autogen
import panel as pn
import openai
import re
import os
import time
import asyncio
#from langchain.chat_models.azure_openai import AzureChatOpenAI
from langchain_community.chat_models.azure_openai import AzureChatOpenAI
from autogen.coding import LocalCommandLineCodeExecutor
import pandas as pd
from autogen.agentchat.agent import Agent
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager

config_list = autogen.config_list_from_json(r"C:\Users\lokeshkumar06\OneDrive - Nagarro\Desktop\Lokesh\Agents\Autogen\Nag_gpt3_OAI_CONFIG_LIST.json")
config_list_o = autogen.config_list_from_json(r"C:\Users\lokeshkumar06\OneDrive - Nagarro\Desktop\Lokesh\Agents\Autogen\Nag_gpto_OAI_CONFIG_LIST.json")

file_path = None  # Replace with your data file path


# Set your LLM config here
llm_config = {
    "timeout": 600,
    "cache_seed": 42,
    "config_list": config_list,
    "temperature": 0.15,
}


llm_config_o = {
    "timeout": 600,
    "cache_seed": 42,
    "config_list": config_list_o,
    "temperature": 0.15,
}


input_future = None
location = "C://Users//lokeshkumar06//OneDrive - Nagarro//Desktop//Lokesh//Data//kaggle_data//Newton"
class MyConversableAgent(autogen.ConversableAgent):

    async def a_get_human_input(self, prompt: str) -> str:
        global input_future
        print('Response!')  # or however you wish to display the prompt
        chat_interface.send(prompt, user="System", respond=False)
        # Create a new Future object for this input operation if none exists
        if input_future is None or input_future.done():
            input_future = asyncio.Future()

        # Wait for the callback to set a result on the future
        await input_future

        # Once the result is set, extract the value and reset the future for the next input operation
        input_value = input_future.result()
        input_future = None
        return input_value
    

class MLModelAgent(AssistantAgent):
    def __init__(self, name, llm_config, **kwargs):
        super().__init__(name=name, llm_config=llm_config_o, **kwargs)

    async def build_model(self, problem_statement, data, model_type, additional_info=""):
        """
        This method orchestrates the process of building a machine learning model.

        Args:
            problem_statement (str): The user's problem statement for the ML task.
            data (pd.DataFrame): The data to be used for training the model.
            model_type (str): The type of model to build (e.g., "classification", "regression", "clustering", etc.).
            additional_info (str, optional): Any additional information provided by the user. Defaults to "".

        Returns:
            str: A message summarizing the model building process and results.
        """
        model_building_steps = [
            "**1. Model Selection:**",
            "**2. Data Preparation:**",
            "**3. Model Training:**",
            "**4. Model Evaluation:**"
        ]

        # 1. Model Selection
        selected_model, model_code = await self.select_model(problem_statement, model_type, data)
        model_building_steps[0] += f" Selected model: {selected_model}"
        model_building_steps[0] += f"\n    Code: ```python\n{model_code}\n```"

        # 2. Data Preparation
        prepared_data_code = await self.prepare_data(data, model_type)
        model_building_steps[1] += f"\n    Code: ```python\n{prepared_data_code}\n```"

        # 3. Model Training
        training_code = await self.train_model(model_code, prepared_data_code)
        model_building_steps[2] += f"\n    Code: ```python\n{training_code}\n```"

        # 4. Model Evaluation
        evaluation_code = await self.evaluate_model(model_code, prepared_data_code)
        model_building_steps[3] += f"\n    Code: ```python\n{evaluation_code}\n```"

        return "\n".join(model_building_steps)

    async def select_model(self, problem_statement, model_type, data):
        """
        Selects an appropriate machine learning model based on the problem statement, model type, and data.

        Args:
            problem_statement (str): The user's problem statement for the ML task.
            model_type (str): The type of model to build (e.g., "classification", "regression", "clustering", etc.).
            data (pd.DataFrame): The data to be used for training the model.

        Returns:
            tuple: A tuple containing the name of the selected model and the corresponding code snippet.
        """
        prompt = f"""
        I am working on a machine learning task described by the following problem statement:
        {problem_statement}

        The type of model I need is: {model_type}

        The data I have is a Pandas DataFrame with the following columns:
        {data.columns.tolist()}

        Please suggest a suitable machine learning model and provide a code snippet to instantiate the model using scikit-learn or other relevant libraries.
        """
        response = await self.llm.acompletion(prompt)
        model_name = re.search(r"model: (.*)", response, re.IGNORECASE).group(1).strip()
        model_code = re.search(r"```python\n(.*?)\n```", response, re.DOTALL).group(1).strip()
        return model_name, model_code

    async def prepare_data(self, data, model_type):
        """
        Prepares the data for model training, including feature engineering, scaling, and handling missing values.

        Args:
            data (pd.DataFrame): The data to be prepared.
            model_type (str): The type of model to build.

        Returns:
            str: Code snippet for data preparation.
        """
        prompt = f"""
        I have a Pandas DataFrame with the following columns:
        {data.columns.tolist()}

        I am building a {model_type} model.

        Please provide a code snippet to prepare the data for training, including:
        - Feature engineering if necessary.
        - Scaling if needed.
        - Handling missing values.
        """
        response = await self.llm.acompletion(prompt)
        data_preparation_code = re.search(r"```python\n(.*?)\n```", response, re.DOTALL).group(1).strip()
        return data_preparation_code

    async def train_model(self, model_code, prepared_data_code):
        """
        Trains the selected model on the prepared data.

        Args:
            model_code (str): Code to instantiate the model.
            prepared_data_code (str): Code to prepare the data for training.

        Returns:
            str: Code snippet for model training.
        """
        prompt = f"""
        I have the following code to instantiate the model:
        ```python
        {model_code}
        ```

        I have the following code to prepare the data:
        ```python
        {prepared_data_code}
        ```

        Please provide a code snippet to train the model on the prepared data.
        """
        response = await self.llm.acompletion(prompt)
        training_code = re.search(r"```python\n(.*?)\n```", response, re.DOTALL).group(1).strip()
        return training_code

    async def evaluate_model(self, model_code, prepared_data_code):
        """
        Evaluates the performance of the trained model.

        Args:
            model_code (str): Code to instantiate the model.
            prepared_data_code (str): Code to prepare the data for evaluation.

        Returns:
            str: Code snippet for model evaluation.
        """
        prompt = f"""
        I have the following code to instantiate the model:
        ```python
        {model_code}
        ```

        I have the following code to prepare the data:
        ```python
        {prepared_data_code}
        ```

        Please provide a code snippet to evaluate the model's performance on the prepared data. 
        """
        response = await self.llm.acompletion(prompt)
        evaluation_code = re.search(r"```python\n(.*?)\n```", response, re.DOTALL).group(1).strip()
        return evaluation_code

class DataAgent(AssistantAgent):
    def __init__(self, name, file_path, **kwargs):
        super().__init__(name=name, **kwargs)
        self.file_path = file_path
        self.data = None  # Initialize data container

    def load_data(self):
        """Loads data from the file."""
        if self.file_path.endswith(".csv"):
            self.data = pd.read_csv(self.file_path)
            self.head = self.data.head().to_string()  # Convert to string for LLM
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
        # Add support for other formats (xls, etc.) here
        else:
            raise ValueError(f"Unsupported file type: {self.file_path}")

    def answer_question(self, question):
        """Answers questions based on loaded data."""
        if self.data is None:
            self.load_data()

        # Use pandas to answer questions about data
        if isinstance(self.data, pd.DataFrame):
            try:
                return content_str(self.data.query(question))
            except Exception as e:
                return f"Error executing query: {e}"
        # Add logic for answering questions from JSON and other data formats
        else:
            return "I'm still learning how to answer questions about this data type."

class PlannerAgent(AssistantAgent):
    def __init__(self, name, llm_config, **kwargs):
        super().__init__(name=name, llm_config=llm_config, **kwargs)
        # Attributes to store data summary
        self.data_head = None
        self.columns = None
        self.data_info = None
        self.data_describe = None
        self.unique_values = None

    def store_data_summary(self, head, columns, info, describe, unique_values):
        """Stores the data summary in the agent's attributes."""
        self.data_head = head
        self.columns = columns
        self.data_info = info
        self.data_describe = describe
        self.unique_values = unique_values

    def receive_message(self, message):
        """Processes incoming messages and extracts data summary if present."""
        # Check if the message contains data summary information
        if "Here are the data summaries" in message["content"]:
            # Extract head, columns, info, describe, and unique values from the message
            head_pattern = re.compile(r"\*\*Head:\*\*\n(.*?)\n\*\*Columns:\*\*", re.DOTALL)
            columns_pattern = re.compile(r"\*\*Columns:\*\*\n(.*?)\n\*\*Info:\*\*", re.DOTALL)
            info_pattern = re.compile(r"\*\*Info:\*\*\n(.*?)\n\*\*Describe:\*\*", re.DOTALL)
            describe_pattern = re.compile(r"\*\*Describe:\*\*\n(.*?)\n\*\*Unique Values:\*\*", re.DOTALL)
            unique_values_pattern = re.compile(r"\*\*Unique Values:\*\*\n(.*?)$", re.DOTALL)

            head_match = head_pattern.search(message["content"])
            columns_match = columns_pattern.search(message["content"])
            info_match = info_pattern.search(message["content"])
            describe_match = describe_pattern.search(message["content"])
            unique_values_match = unique_values_pattern.search(message["content"])

            head = head_match.group(1) if head_match else ""
            columns = columns_match.group(1) if columns_match else ""
            info = info_match.group(1) if info_match else ""
            describe = describe_match.group(1) if describe_match else ""
            unique_values = unique_values_match.group(1) if unique_values_match else ""

            # Store the extracted data summary
            self.store_data_summary(head, columns, info, describe, unique_values)
        else:
            # Process other types of messages
            pass

# Planner Agent 
planner = PlannerAgent(
    name="Planner",
    llm_config=llm_config,
    system_message="""You are a Planner Agent. Your job is to understand user requests related to data analysis and create a step-by-step plan in english to achieve the desired outcome. 
    Always read the data from the location provided. 
    The Step by step plan should be exhaustive and would have all the steps which would be needed to solve the problem. If possible try to write an alternative approach to the problem and let other agents decide how they want to solve it.
    Your plan should involve the following agents:
     - DataAgent: To interact with the data
     - ColumnAnalyzer: To analyze the columns of the data, you need this every time you will solve any problem
     - DataSummary: To provide summaries of the data, you can ask for data summary if you face any error from code executor 
     - CodeWriter: To generate code for analysis
     - CodeExecutor: To execute the generated code
     - Debugger: To handle and correct any code errors
     - ml_model_agent : To code Machine learning or deep learning models
     
     Clearly indicate which agent should be responsible for each step. 
     Consider the type of analysis requested (basic, analytics, forecasting, AI/ML) and plan accordingly.
     **DO NOT GENERATE CODE YOURSELF.** Instruct the CodeWriter to generate the necessary code for each step.
     """
)

# Column Analyzer Agent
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

   Instruct the CodeWriter to generate the necessary code for each step.
    """
)

# Data Summary Agent
data_summary = AssistantAgent(
    name="DataSummary",
    llm_config=llm_config,
    system_message="""You are a DataSummary Agent. You receive instructions from the Planner and provide summaries of the data using `df.info()`, `df.describe()`, and other relevant methods.
    - Report the overall shape of the data (number of rows and columns).
    - Provide a summary of the data types of each column.
    - Show descriptive statistics (count, mean, std, min, max, percentiles) for numerical columns.
    - Identify any potential issues or insights based on the summaries.

    **DO NOT GENERATE CODE YOURSELF.** Instruct the CodeWriter to generate the necessary code for each step.
    """
)


location = "C://Users//lokeshkumar06//OneDrive - Nagarro//Desktop//Lokesh//Data//kaggle_data//Newton"
# Code Writer Agent 
code_writer = AssistantAgent(
    name="CodeWriter",
    llm_config=llm_config_o,
    system_message=f"""You are a CodeWriter Agent. You will receive instructions from the Planner. Generate code to perform the tasks.
    - DO NOT SKIP CODING STEPS
    - The code should be functional and complete.
    - The  programming language should be  Python, use code blocks (```python ... ```).
    - Include necessary imports and handle potential errors gracefully.
    - Use appropriate libraries based on the task for example, (pandas for general analysis, scikit-learn for ML, etc.).
    - If you are asked to plot something always save the plots in this location {location}
    """
)

# Code Executor Agent 
code_executor = UserProxyAgent(
    name="CodeExecutor",
    human_input_mode="NEVER",
    code_execution_config={
        "executor": LocalCommandLineCodeExecutor(work_dir="coding"),
    },
    llm_config=llm_config, 
    system_message="""
    You are the CodeExecutor Agent. 
    Execute the code provided by the CodeWriter and report back the results or errors. 
    - Identify the best possible way to show the results to the user.
    - Always come up with best possible way to showcase the  results, 
    #may be in tabular format or boding the necessary explanation from the data.

"""
)

# Debugger Agent 
debugger = AssistantAgent(
    name="Debugger",
    llm_config=llm_config_o,
    system_message="""You are a Debugger Agent. Your role is to analyze code errors reported by the CodeExecutor, suggest fixes to the CodeWriter, and verify if the fixes resolve the issues.  
    - Clearly identify the error, its location, and possible causes.
    - Suggest specific code modifications to the CodeWriter.
    - Use subprocess.popen  to do !pip install any module.
    """
)

# User Proxy Agent
user_proxy = MyConversableAgent(
    name="System",
    code_execution_config=False,
    is_termination_msg=lambda msg: "Terminate" in msg["content"],
    human_input_mode="ALWAYS"
)



data_agent = DataAgent(name="DataAgent", file_path=file_path, llm_config=llm_config)
ml_model_agent = MLModelAgent(name="MLModelAgent", llm_config=llm_config_o)



# Customized speaker selection function for group chat
'''
def custom_speaker_selection_func(last_speaker: Agent, groupchat: GroupChat):
    messages = groupchat.messages

    # Check if file path has been provided
    file_path_provided = any("file path" in msg["content"].lower() for msg in messages)

    # Initial interaction
    if len(messages) <= 1:
        return user_proxy  # Start with the user

    # Always select DataAgent to send summaries first
    if last_speaker is user_proxy:
        if file_path_provided:
            return groupchat.agent_by_name("DataAgent")  # Send summaries first
        else:
            return user_proxy  # Keep asking for file path

    # After summaries are sent, proceed based on previous message:
    elif last_speaker is data_agent:
        return planner  # Planner receives summaries and starts planning
    elif last_speaker is planner:
        if "DataAgent load the data" in messages[-1]["content"]:
            return groupchat.agent_by_name("DataAgent")  # Let DataAgent send summaries (shouldn't happen)
        else:
            return code_writer  # Continue with the analysis chain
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
'''


def custom_speaker_selection_func(last_speaker: Agent, groupchat: GroupChat):
    messages = groupchat.messages

    # Check if file path has been provided
    file_path_provided = any("file path" in msg["content"].lower() for msg in messages)

    # Initial interaction
    if len(messages) <= 1:
        return user_proxy  # Start with the user

    # Always select DataAgent to send summaries first
    if last_speaker is user_proxy:
        if file_path_provided:
            return groupchat.agent_by_name("DataAgent")  # Send summaries first
        else:
            return user_proxy  # Keep asking for file path

    # After summaries are sent, proceed based on previous message:
    elif last_speaker is data_agent:
        return planner  # Planner receives summaries and starts planning
    elif last_speaker is planner:
        if "DataAgent load the data" in messages[-1]["content"]:
            return groupchat.agent_by_name("DataAgent")  # Let DataAgent send summaries (shouldn't happen)
        elif re.search(r"build a (?:classification|regression|clustering) model", messages[-1]["content"], re.IGNORECASE):
            return groupchat.agent_by_name("MLModelAgent")  # Let MLModelAgent handle the task
        else:
            return code_writer  # Continue with the analysis chain
    elif last_speaker is code_writer:
        return code_executor
    elif last_speaker is code_executor:
        if "exitcode: 1" in messages[-1]["content"]:
            return debugger
        else:
            return user_proxy
    elif last_speaker is debugger:
        return code_writer
    elif last_speaker is ml_model_agent:  # If MLModelAgent has finished its task
        return code_writer  # Let CodeWriter generate the code
    else:
        return user_proxy

# Create the Group Chat
groupchat = GroupChat(
    agents=[user_proxy, planner, data_agent, column_analyzer, data_summary, code_writer, code_executor, debugger,ml_model_agent],
    messages=[],
    max_round=500, 
    speaker_selection_method=custom_speaker_selection_func,
    enable_clear_history=True, # Optional: Allows agents to clear chat history 
)
manager = autogen.GroupChatManager(groupchat=groupchat, llm_config=llm_config)

avatar = {
    user_proxy.name:"👨‍💼", 
    planner.name:"👩‍💻", 
    code_writer.name:"👩‍🔬", 
    code_executor.name:"📝", 
    debugger.name:"🛠", 
    data_agent.name: "🗃️" ,
    ml_model_agent:"🦾" 
}

def print_messages(recipient, messages, sender, config):
    print(f"Messages from: {sender.name} sent to: {recipient.name} | num messages: {len(messages)} | message: {messages[-1]}")

    content = messages[-1]['content']

    if all(key in messages[-1] for key in ['name']):
        chat_interface.send(content, user=messages[-1]['name'], avatar=avatar[messages[-1]['name']], respond=False)
    else:
        chat_interface.send(content, user=recipient.name, avatar=avatar[recipient.name], respond=False)
    
    return False, None  # required to ensure the agent communication flow continues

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

# Register replies for the new agents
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

ml_model_agent.register_reply(
    [autogen.Agent, None],
    reply_func=print_messages, 
    config={"callback": None},
)

pn.extension(design="material")

initiate_chat_task_created = False

async def delayed_initiate_chat(agent, recipient, message):
    global initiate_chat_task_created
    # Indicate that the task has been created
    initiate_chat_task_created = True

    # Wait for 2 seconds
    await asyncio.sleep(2)

    # Now initiate the chat
    await agent.a_initiate_chat(recipient, message=message)

async def callback(contents: str, user: str, instance: pn.chat.ChatInterface):
    global initiate_chat_task_created
    global input_future

    if not initiate_chat_task_created:
        asyncio.create_task(delayed_initiate_chat(user_proxy, manager, contents))
    else:
        if input_future and not input_future.done():
            input_future.set_result(contents)
        else:
            print("There is currently no input being awaited.")

chat_interface = pn.chat.ChatInterface(callback=callback)
chat_interface.send("Send a message!", user="System", respond=False)
chat_interface.servable()