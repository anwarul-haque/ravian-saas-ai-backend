import autogen
from ai.user_proxy_webagent import UserProxyWebAgent
from ai.groupchatweb import GroupChatManagerWeb
import asyncio
import re
import pandas as pd
import io
import os
import uuid



# config_list = autogen.config_list_from_json("./config_list.json")
# config_list_o = autogen.config_list_from_json("./config_list_o.json")

config_list = [
    {
        "model": "gpt-4o-mini",
    }
    # {
    #     "model": "gpt-4o"
    # }
]
llm_config_assistant = {
    "model": "gpt-4o-mini",
    "temperature": 0,
    "config_list": config_list,
}

llm_config_proxy = {
    "model": "gpt-4o-mini",
    "temperature": 0,
    "config_list": config_list,
}


class DataAgent(autogen.AssistantAgent):
    def __init__(self, name, groupchat, file_path=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.file_path = file_path
        self.data = None
        self.groupchat = groupchat

    def load_data(self):
        if self.file_path.endswith(".csv"):
            self.data = pd.read_csv(self.file_path)
            self.head = self.data.head().to_string()
            self.columns = list(self.data.columns)
            self.info = self.data.info()
            self.describe = self.data.describe().to_string()

            planner_agent = self.groupchat.agent_by_name("Planner")
            planner_agent.send(f"""Here are the data summaries:
                **Head:**
                {self.head}
                **Columns:**
                {self.columns}
                **Info:**
                {self.info}
                **Describe:**
                {self.describe}
                """, recipient=planner_agent)
            self.groupchat.last_speaker = planner_agent
        
        elif self.file_path.endswith(".xlsx"):
            self.data = pd.read_excel(self.file_path, engine="calamine")
            self.head = self.data.head().to_string()
            self.columns = list(self.data.columns)
            self.info = self.data.info()
            self.describe = self.data.describe().to_string()

            planner_agent = self.groupchat.agent_by_name("Planner")
            planner_agent.send(f"""Here are the data summaries:
                **Head:**
                {self.head}
                **Columns:**
                {self.columns}
                **Info:**
                {self.info}
                **Describe:**
                {self.describe}
                """, recipient=planner_agent)
            self.groupchat.last_speaker = planner_agent

        # elif self.file_path.endswith(".parquet"):
        #     self.data = pd.read_parquet(self.file_path)
        #     self.head = self.data.head().to_string()
        #     self.columns = list(self.data.columns)
        #     self.info = self.data.info()
        #     self.describe = self.data.describe().to_string()

        #     planner_agent = self.groupchat.agent_by_name("Planner")
        #     planner_agent.send(f"""Here are the data summaries:
        #         **Head:**
        #         {self.head}
        #         **Columns:**
        #         {self.columns}
        #         **Info:**
        #         {self.info}
        #         **Describe:**
        #         {self.describe}
        #         """, recipient=planner_agent)
        #     self.groupchat.last_speaker = planner_agent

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


class PlannerAgent(autogen.AssistantAgent):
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

            # Store the extracted data summary
            self.store_data_summary(
                head, columns, info, describe, unique_values)
        else:
            # Process other types of messages
            pass
#############################################################################################
# this is where you put your Autogen logic, here I have a simple 2 agents with a function call


class AutogenChat():
    def __init__(self, chat_id=None, websocket=None, file_path=None, groupchat=None):
        self.websocket = websocket
        self.chat_id = chat_id
        self.client_sent_queue = asyncio.Queue()
        self.client_receive_queue = asyncio.Queue()
        self.groupchat = groupchat
        chart_location = os.path.join('../static')
        # print(chart_location)
        # chart_location = '/home/ubuntu/Ravian-SaaS-ai-backend/static'
        # chart_location = f'E:\\dt\\project\\Ravian-SaaS-ai-backend\\static'

        filename = f"{str(uuid.uuid4())}_chart.png"
        # Planner Agent
        self.planner = PlannerAgent(
            name="Planner",
            llm_config=llm_config_assistant,
            system_message=f"""You are a Planner Agent. Your job is to understand user requests related to data analysis and create a step-by-step plan in english to achieve the desired outcome. 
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
     - Please generate code that saves a chart to the specified location '{chart_location}', ensuring the filename is unique using a UUID. After saving, print the message 'Chart saved as \'{'unique_filename'}_chart.png\'', where 'unique_filename' is the generated file name."
     
     
     Clearly indicate which agent should be responsible for each step. 
     Consider the type of analysis requested (basic, analytics, forecasting, AI/ML) and plan accordingly.
     **DO NOT GENERATE CODE YOURSELF.** Instruct the CodeWriter to generate the necessary code for each step.
            """
        )

        # Column Analyzer Agent
        self.column_analyzer = autogen.AssistantAgent(
            name="ColumnAnalyzer",
            llm_config=llm_config_assistant,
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
        self.data_summary = autogen.AssistantAgent(
            name="DataSummary",
            llm_config=llm_config_assistant,
            system_message="""You are a DataSummary Agent. You receive instructions from the Planner and provide summaries of the data using `df.info()`, `df.describe()`, and other relevant methods.
            - Report the overall shape of the data (number of rows and columns).
            - Provide a summary of the data types of each column.
            - Show descriptive statistics (count, mean, std, min, max, percentiles) for numerical columns.
            - Identify any potential issues or insights based on the summaries.
             **DO NOT GENERATE CODE YOURSELF.** Instruct the CodeWriter to generate the necessary code for each step.
            """
        )


        self.proc_completion = autogen.AssistantAgent(
        name="process_completion",
        llm_config=llm_config_assistant,
        description="Let group manager know that the process is completed. ",
        system_message="""Respond back with tabular format for sequential info.
        ALways provide the tabular response in Markdown. For example data head should be shown in markdown and so all the tabular information should be processsed in markdown only
        Sequential informattion should be provided with compllete information.
        $$$ recommend two new question based on last asked question $$$
        """)

        # Code Writer Agent
        self.code_writer = autogen.AssistantAgent(
            name="CodeWriter",
            llm_config=llm_config_assistant,
            system_message=f"""You are a CodeWriter Agent. You receive instructions from the Planner and generate code to perform data analysis tasks.
            - The code should be functional and complete.
            - Specify the programming language (e.g., Python) using code blocks (```python ... ```).
            - Include necessary imports and handle potential errors gracefully.
            - Use appropriate libraries based on the task (pandas for general analysis, scikit-learn for ML, etc.).
            - Please generate code that saves a chart to the specified location '{chart_location}', ensuring the filename is unique using a UUID. After saving, print the message 'Chart saved as \'{'unique_filename'}_chart.png\'', where 'unique_filename' is the generated file name."

            """
        )

        # Code Executor Agent
        self.code_executor = autogen.UserProxyAgent(
            name="CodeExecutor",
            human_input_mode="NEVER",
            code_execution_config={
                "executor": autogen.coding.LocalCommandLineCodeExecutor(work_dir="coding", timeout=3000),
            },
            llm_config=llm_config_assistant,
            system_message=f''' You are the CodeExecutor Agent.
  Execute the code provided by the CodeWriter and report back the results or errors.
  - The results are expected to be in a tabular format.
  - Identify the best possible way to show the results to the user. This may involve presenting the data as a markdown table for easy readability.
  - Always come up with the best possible way to showcase the results, whether in a tabular format or by providing a clear explanation derived from the data.
            '''
        )

        # Debugger Agent
        self.debugger = autogen.AssistantAgent(
            name="Debugger",
            llm_config=llm_config_assistant,
            system_message=f"""You are a Debugger Agent. Your role is to analyze code errors reported by the CodeExecutor, suggest fixes to the CodeWriter, and verify if the fixes resolve the issues.  
    - Clearly identify the error, its location, and possible causes.
    - Suggest specific code modifications to the CodeWriter.
    - Use subprocess.popen  to do !pip install any module.
            """
        )


        self.user_proxy = UserProxyWebAgent(
            name="user_proxy",
            human_input_mode="ALWAYS",
            system_message="""You ask for ideas for a specific topic""",
            max_consecutive_auto_reply=5,
            is_termination_msg=lambda x: x.get("content", "") and x.get(
                "content", "").rstrip().endswith("TERMINATE"),
            code_execution_config=False,
        )

        def print_messages(recipient, messages, sender, config):
            print(
                f"Messages from: {sender.name} sent to: {recipient.name} | num messages: {len(messages)} | message: {messages[-1]}")

            # content = messages[-1]['content']
            if 'name' not in messages[-1].keys():
                self.client_receive_queue.put_nowait(messages[-1])
            else:
                self.client_receive_queue.put_nowait({'content': messages[-1]['content'], 'name': messages[-1]['name'], 'role': messages[-1]['role']})
                # self.client_receive_queue.put_nowait(messages[-1])

            return False, None

        self.user_proxy.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )

        self.planner.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )

        # Register replies for the new agents
        self.column_analyzer.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )

        self.data_summary.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )

        self.code_writer.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )

        self.code_executor.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )

        self.debugger.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )


        self.proc_completion.register_reply(
            [autogen.Agent, None],
            reply_func=print_messages,
            config={"callback": None},
        )

        # add the queues to communicate
        self.user_proxy.set_queues(
            self.client_sent_queue, self.client_receive_queue)

        self.data_agent = DataAgent(
            name="DataAgent", groupchat=self.groupchat, llm_config=llm_config_assistant)
        self.groupchat = autogen.GroupChat(agents=[self.proc_completion,self.user_proxy, self.planner, self.data_agent, self.column_analyzer, self.data_summary, self.code_writer,
                                           self.code_executor, self.debugger], messages=[], speaker_selection_method=self.custom_speaker_selection_func, max_round=500)
        self.manager = GroupChatManagerWeb(
            groupchat=self.groupchat, llm_config=llm_config_assistant, human_input_mode="ALWAYS")

    def custom_speaker_selection_func(self, last_speaker: autogen.agentchat.agent.Agent, groupchat: autogen.GroupChat):
        messages = groupchat.messages
        file_path_provided = any(
            "xx_xx" in msg["content"].lower() for msg in messages)
        # file_path = None
        if file_path_provided:
            for msg in messages:
                if "xx_xx" in msg["content"].lower():
                    # file_path = msg["content"][9:]
                    file_path = msg["content"].split()[-1]
                    print("###########File Path is ", file_path)
                    self.data_agent.file_path = file_path
                    self.data_agent.groupchat = groupchat
                    self.data_agent.load_data()
            if len(messages) <= 1:
                return self.user_proxy
            if last_speaker is self.user_proxy:
                if file_path_provided:
                    if file_path:
                        self.data_agent.file_path = file_path
                        self.data_agent.groupchat = groupchat
                    # self.data_agent.answer_question(messages)
                    return groupchat.agent_by_name("DataAgent")
                else:
                    return self.user_proxy
            elif last_speaker is self.data_agent:
                return self.planner
            elif last_speaker is self.planner:
                if "DataAgent load the data" in messages[-1]["content"]:
                    return groupchat.agent_by_name("DataAgent")
                else:
                    return self.code_writer
            elif last_speaker is self.code_writer:
                return self.code_executor
            elif last_speaker is self.code_executor:
                if "exitcode: 1" in messages[-1]["content"]:
                    return self.debugger
                else:
                    return self.proc_completion
            elif last_speaker is self.debugger:
                return self.code_writer  
            elif last_speaker is self.proc_completion:
                return self.user_proxy  
            else:
                return self.user_proxy
            # file remove logic here in coding folder 
        return self.user_proxy

    async def start(self, message):
        await self.user_proxy.a_initiate_chat(
            self.manager,
            clear_history=True,
            message=message
        )