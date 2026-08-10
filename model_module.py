import torch
import torch.nn as nn

class SingleStepLSTM(nn.Module):
    """
    LSTM designed to predict a single forward step (t+1).
    Optimized for short-term accuracy but requires recursive unrolling for multi-step horizons.
    """
    def __init__(self, input_dim, hidden_dim, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1) # Outputs single predicted step

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class DirectMultiStepLSTM(nn.Module):
    """
    Processes the historical sequence and maps the final hidden state 
    directly to a full multi-step horizon via a fully connected layer.
    """
    def __init__(self, input_dim, hidden_dim, num_layers, horizon):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, horizon) # Outputs entire horizon simultaneously

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class EncoderDecoderLSTM(nn.Module):
    """
    Seq2Seq architecture. The Encoder generates a context vector from history, 
    and the Decoder sequentially generates predictions autoregressively.
    """
    def __init__(self, input_dim, hidden_dim, num_layers, horizon):
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        # Decoder input dimension is 1 (takes previous step's target prediction)
        self.decoder = nn.LSTM(1, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # Encode History
        _, (hidden, cell) = self.encoder(x)
        
        batch_size = x.size(0)

        dec_input = x[:, -1, 0].view(batch_size, 1, 1)
        
        outputs = []
        
        # Decode Sequence Autoregressively
        for _ in range(self.horizon):
            out, (hidden, cell) = self.decoder(dec_input, (hidden, cell))
            pred = self.fc(out[:, 0, :])
            outputs.append(pred)
            # Feed current prediction as input to next step
            dec_input = pred.unsqueeze(1) 
            
        return torch.cat(outputs, dim=1)