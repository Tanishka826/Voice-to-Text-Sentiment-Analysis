# =====================================================
# Import Libraries
# =====================================================

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

from dataset import X, y
from model import LSTMModel

# =====================================================
# Device Configuration
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device :", device)

# =====================================================
# Label Encoding
# =====================================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

num_classes = len(encoder.classes_)

print("\nClasses :")

print(encoder.classes_)

# =====================================================
# Convert to Tensor
# =====================================================

X = torch.tensor(X, dtype=torch.float32)

X = X.unsqueeze(1)

y = torch.tensor(y, dtype=torch.long)

# =====================================================
# Train Test Split
# =====================================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# =====================================================
# DataLoader
# =====================================================

train_dataset = torch.utils.data.TensorDataset(X_train, y_train)

test_dataset = torch.utils.data.TensorDataset(X_test, y_test)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# =====================================================
# Create Model
# =====================================================

model = LSTMModel(
    input_size=180,
    hidden_size=256,
    num_classes=num_classes
).to(device)

print(model)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0003
)

epochs = 60

# =====================================================
# Training Loop
# =====================================================

loss_history = []

for epoch in range(epochs):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    print(f"\n{'='*60}")
    print(f"Epoch {epoch+1}/{epochs}")
    print(f"{'='*60}")

    for batch_no, (batch_x, batch_y) in enumerate(train_loader):

        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        outputs = model(batch_x)

        loss = criterion(outputs, batch_y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        correct += (predicted == batch_y).sum().item()

        total += batch_y.size(0)

        print(f"Batch {batch_no+1:02d} | Loss = {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)

    train_accuracy = 100 * correct / total

    loss_history.append(avg_loss)

    print(f"\nEpoch Loss : {avg_loss:.4f}")
    print(f"Training Accuracy : {train_accuracy:.2f}%")

    # =====================================================
# Testing
# =====================================================

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for batch_x, batch_y in test_loader:

        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        outputs = model(batch_x)

        _, predicted = torch.max(outputs, 1)

        correct += (predicted == batch_y).sum().item()

        total += batch_y.size(0)

test_accuracy = 100 * correct / total

print("\n" + "=" * 60)
print(f"Test Accuracy : {test_accuracy:.2f}%")
print("=" * 60)

# =====================================================
# Save Model
# =====================================================

import os

os.makedirs("saved_models", exist_ok=True)

torch.save(model.state_dict(), "saved_models/lstm_emotion_model.pth")

print("\nModel Saved Successfully!")

# =====================================================
# Plot Loss Graph
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(loss_history, marker='o')

plt.title("Training Loss vs Epoch")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.show()