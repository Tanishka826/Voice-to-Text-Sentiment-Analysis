import torch
import torch.nn as nn


class LSTMModel(nn.Module):

    def __init__(self, input_size, hidden_size, num_classes):

        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = 2

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )

        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(hidden_size, 128)

        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):

        h0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        c0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        out, _ = self.lstm(x, (h0, c0))

        out = out[:, -1, :]

        out = self.dropout(out)

        out = self.fc1(out)

        out = self.relu(out)

        out = self.fc2(out)

        return out


if __name__ == "__main__":

    model = LSTMModel(
        input_size=180,
        hidden_size=256,
        num_classes=8
    )

    print(model)