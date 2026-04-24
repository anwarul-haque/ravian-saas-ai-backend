import autogen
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