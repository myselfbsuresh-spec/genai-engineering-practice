import os
from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent

def addFile(fileName:str)->str:
    """create a new file in current directory"""
    if not os.path.exists(fileName):
        with open(fileName, 'w') as f:
          pass
        print(f"File '{fileName}' created successfully.")
    else:   
        print(f"File '{fileName}' already exists.")
    

def addFolder(folderName:str)->str:
    """create a new folder in current directory"""
    if not os.path.exists(folderName):
        os.makedirs(folderName)
        print(f"Folder '{folderName}' created successfully.")
    else:   
        print(f"Folder '{folderName}' already exists.")

def deleteFile(fileName:str)->str:
    """delete a file in current directory"""
    if os.path.exists(fileName):
        os.remove(fileName)
        print(f"File '{fileName}' deleted successfully.")
    else:   
        print(f"File '{fileName}' does not exist.")

def copyFile(source:str, destination:str)->str:
    """copy a file from source to destination"""
    if os.path.exists(source):
        with open(source, 'r') as f:
            content = f.read()
        with open(destination, 'w') as f:
            f.write(content)
        print(f"File '{source}' copied to '{destination}' successfully.")
    else:   
        print(f"File '{source}' does not exist.")

agent = create_agent(
    model="groq:llama-3.3-70b-versatile",
    tools=[addFile, addFolder, deleteFile,copyFile]
)

response = agent.invoke(
    {"messages": [{"role": "user", "content": "create a new folder in current directory with name test"}]}
    )

print("========================response:=========================")
print(response)
print("========================response.content:=========================")
print(response["messages"][-1].content)