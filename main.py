import os
import json
import random
import datetime
import time
import sys

import nltk
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Function to ensure NLTK data is downloaded
def ensure_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt_tab')
        nltk.data.find('corpora/wordnet')
        nltk.data.find('corpora/omw-1.4')
    except LookupError:
        print("Downloading required NLTK data...")
        nltk.download('punkt_tab', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        print("NLTK data downloaded successfully!")

# Download required NLTK data only if not already present
ensure_nltk_data()

class ChatbotModel(nn.Module):
    
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()
        
        self.fcl = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.relu(self.fcl(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x 
        
        
class ChatbotAssistant:
    
    def __init__(self, intents_path, function_mappings=None, typing_speed=0.05):
        self.model = None
        self.intents_path = intents_path
        
        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}
        
        self.function_mappings = function_mappings
        self.typing_speed = typing_speed  # Delay between characters
        
        self.X = None
        self.y = None
        
    def type_text(self, text):
        """Simulate typing effect by printing characters one by one"""
        for char in text:
            print(char, end='', flush=True)
            time.sleep(self.typing_speed)
        print()  # New line after typing is complete
        
    def show_thinking(self):
        """Show thinking animation"""
        thinking_chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        for _ in range(3):  # Show for about 0.3 seconds
            for char in thinking_chars:
                print(f'\r{char} Thinking...', end='', flush=True)
                time.sleep(0.03)
        print('\r' + ' ' * 15 + '\r', end='')  # Clear the thinking line
        
    @staticmethod
    def tokenize_and_lemmatize(text):
        lemmatizer = nltk.WordNetLemmatizer()
        
        words = nltk.word_tokenize(text)
        words = [lemmatizer.lemmatize(word.lower()) for word in words]
        
        return words
        
    def bag_of_words(self, words):
        return [1 if word in words else 0 for word in self.vocabulary]

    def parse_intents(self):
        lemmatizer = nltk.WordNetLemmatizer()
        
        if os.path.exists(self.intents_path):
            with open(self.intents_path, 'r') as f:
                intents_data = json.load(f)
                
                for intent in intents_data['intents']:
                    if intent['tag'] not in self.intents:
                        self.intents.append(intent['tag'])
                        self.intents_responses[intent['tag']] = intent['responses']
                        
                    for pattern in intent['patterns']:
                        pattern_words = self.tokenize_and_lemmatize(pattern)
                        self.vocabulary.extend(pattern_words)
                        self.documents.append((pattern_words, intent['tag']))
                        
                self.vocabulary = sorted(set(self.vocabulary))
                    
    def prepare_data(self):
        bags = []
        indices = []
        
        for document in self.documents:
            words = document[0]
            bag = self.bag_of_words(words)
            
            intent_index = self.intents.index(document[1])
            
            bags.append(bag)
            indices.append(intent_index)
            
        self.X = np.array(bags)
        self.y = np.array(indices)
        
    def train_model(self, batch_size, lr, epochs):
        X_tensor = torch.tensor(self.X, dtype=torch.float32)
        y_tensor = torch.tensor(self.y, dtype=torch.long)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.model = ChatbotModel(self.X.shape[1], len(self.intents))
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        for epoch in range(epochs):
            running_loss = 0.0
            
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(loader):.4f}")
            
    def save_model(self, model_path, dimensions_path):
        torch.save(self.model.state_dict(), model_path)
        
        with open(dimensions_path, 'w') as f:
            json.dump({
                'input_size': self.X.shape[1], 
                'output_size': len(self.intents), 
                'vocabulary': self.vocabulary, 
                'intents': self.intents, 
                'intents_responses': self.intents_responses
            }, f)
            
    def load_model(self, model_path, dimensions_path):
        with open(dimensions_path, 'r') as f:
            data = json.load(f)
        
        # Check if this is an old format file (backward compatibility)
        if 'vocabulary' not in data:
            print("Old model format detected. Parsing intents to get vocabulary...")
            self.parse_intents()  # This will populate vocabulary, intents, and responses
        else:
            # New format - load everything from the file
            self.vocabulary = data['vocabulary']
            self.intents = data['intents']
            self.intents_responses = data['intents_responses']
        
        self.model = ChatbotModel(data['input_size'], data['output_size'])
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        
    def process_message(self, input_message):
        # Show thinking animation
        self.show_thinking()
        
        words = self.tokenize_and_lemmatize(input_message)
        bag = self.bag_of_words(words)
        
        bag_tensor = torch.tensor([bag], dtype=torch.float32)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(bag_tensor)
            
        predicted_class_index = torch.argmax(predictions, dim=1).item()
        predicted_intent = self.intents[predicted_class_index]
        
        # Check if there's a custom function for this intent
        if self.function_mappings and predicted_intent in self.function_mappings:
            # Call the function and get its return value
            function_result = self.function_mappings[predicted_intent]()
            
            # If the function returns something, use it; otherwise fall back to responses
            if function_result is not None:
                if isinstance(function_result, list):
                    response = f"Here are your stocks: {', '.join(function_result)}"
                else:
                    response = str(function_result)
                return response
        
        # Fall back to predefined responses
        if predicted_intent in self.intents_responses and self.intents_responses[predicted_intent]:
            response = random.choice(self.intents_responses[predicted_intent])
            return response
        else:
            return "I'm not sure how to respond to that."


# Enhanced function library
def get_stocks():
    stocks = ['APPLE', 'META', 'NVIDIA', 'GS', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    return random.sample(stocks, random.randint(3, 5))

def get_weather():
    weather_conditions = ['sunny', 'cloudy', 'rainy', 'snowy', 'windy', 'foggy']
    temp = random.randint(15, 35)
    condition = random.choice(weather_conditions)
    return f"Today's weather is {condition} with a temperature of {temp}°C"

def get_time():
    now = datetime.datetime.now()
    return f"Current time is {now.strftime('%H:%M:%S')}"

def get_date():
    today = datetime.date.today()
    return f"Today is {today.strftime('%A, %B %d, %Y')}"

def calculate_tip(amount=50):
    """Calculate tip for a random bill amount"""
    tip_15 = amount * 0.15
    tip_18 = amount * 0.18
    tip_20 = amount * 0.20
    return f"For a ${amount:.2f} bill:\n15% tip: ${tip_15:.2f}\n18% tip: ${tip_18:.2f}\n20% tip: ${tip_20:.2f}"

def get_motivational_quote():
    quotes = [
        "The only way to do great work is to love what you do. - Steve Jobs",
        "Innovation distinguishes between a leader and a follower. - Steve Jobs",
        "Code is like humor. When you have to explain it, it's bad. - Cory House",
        "First, solve the problem. Then, write the code. - John Johnson",
        "Experience is the name everyone gives to their mistakes. - Oscar Wilde",
        "The best error message is the one that never shows up. - Thomas Fuchs"
    ]
    return random.choice(quotes)

def get_dev_tip():
    tips = [
        "Always write comments for complex logic - your future self will thank you!",
        "Use version control for everything, even small personal projects.",
        "Test early, test often. Automated tests save time in the long run.",
        "Keep learning new technologies, but master the fundamentals first.",
        "Code reviews aren't criticism - they're opportunities to learn and improve.",
        "Break large problems into smaller, manageable pieces."
    ]
    return random.choice(tips)

def random_fact():
    facts = [
        "The first computer programmer was Ada Lovelace in 1843.",
        "Python was named after Monty Python's Flying Circus.",
        "The term 'bug' in programming comes from an actual bug found in a computer in 1947.",
        "JavaScript was created in just 10 days.",
        "The first website ever created is still online: http://info.cern.ch/",
        "Linux powers about 96.3% of the world's top 1 million web servers."
    ]
    return random.choice(facts)

if __name__ == "__main__":
    # Training - run this once to create the model
    # assistant = ChatbotAssistant('intents.json', function_mappings={
    #     'stocks': get_stocks,
    #     'weather': get_weather,
    #     'time': get_time,
    #     'date': get_date,
    #     'tip_calculator': calculate_tip,
    #     'motivational': get_motivational_quote,
    #     'dev_tip': get_dev_tip,
    #     'fun_fact': random_fact
    # })
    # assistant.parse_intents()
    # assistant.prepare_data()
    # assistant.train_model(batch_size=8, lr=0.001, epochs=100)
    # assistant.save_model('chatbot_model.pth', 'dimensions.json')
    
    # print("Model trained and saved successfully!")
    # print("Now comment out the training lines and uncomment the inference lines to use the chatbot.")
    
    # For inference - using the trained model
    assistant = ChatbotAssistant('intents.json', function_mappings={
        'stocks': get_stocks,
        'weather': get_weather,
        'time': get_time,
        'date': get_date,
        'tip_calculator': calculate_tip,
        'motivational': get_motivational_quote,
        'dev_tip': get_dev_tip,
        'fun_fact': random_fact
    }, typing_speed=0.03)  # Adjust speed: lower = faster, higher = slower
    
    assistant.load_model('chatbot_model.pth', 'dimensions.json')
    
    print("🤖 AI Chatbot loaded successfully!")
    print("💡 Try: 'hello', 'stocks', 'what time is it', 'motivate me', 'help'")
    print("⌨️  Type '/quit' to exit")
    print("─" * 50)
    print()
    
    while True:
        try:
            message = input('You: ')
            
            if message.lower() in ['/quit', 'quit', 'exit']:
                print()
                assistant.type_text("Bot: Thanks for chatting! Goodbye! 👋")
                break
                
            if message.strip() == '':
                continue
                
            response = assistant.process_message(message)
            print("Bot: ", end='')
            assistant.type_text(response)
            print()
            
        except KeyboardInterrupt:
            print("\n")
            assistant.type_text("Bot: Goodbye! 👋")
            break
        except Exception as e:
            print(f"Bot: Sorry, I encountered an error: {e}")
            print()