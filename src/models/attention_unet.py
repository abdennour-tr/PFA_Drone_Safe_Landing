import torch
import torch.nn as nn
from segmentation_models_pytorch.encoders import get_encoder

class AttentionGate(nn.Module):
    """
    Attention Gate (AG) block as proposed in Oktay et al. (2018).
    Applies spatial attention on encoder skip connection features using the gating signal from the decoder.
    """
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # g: gating signal from lower decoder layer (resolution H_g, W_g)
        # x: skip connection from encoder layer (resolution H_x, W_x)
        g_in = self.W_g(g)
        x_in = self.W_x(x)
        
        # Upsample gating signal representation to match skip connection if sizes differ
        if g_in.shape[2:] != x_in.shape[2:]:
            g_in = nn.functional.interpolate(g_in, size=x_in.shape[2:], mode='bilinear', align_corners=True)
            
        join = self.relu(g_in + x_in)
        attn_coeff = self.psi(join)
        
        # Upsample attention map to match original skip connection size if sizes differ
        if attn_coeff.shape[2:] != x.shape[2:]:
            attn_coeff = nn.functional.interpolate(attn_coeff, size=x.shape[2:], mode='bilinear', align_corners=True)
            
        return x * attn_coeff


class AttentionDecoderBlock(nn.Module):
    """
    Decoder block with integrated Attention Gate.
    Upsamples decoder features, applies Attention Gate to encoder skip connection,
    concatenates them, and applies a double conv layer.
    """
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super(AttentionDecoderBlock, self).__init__()
        # Attention Gate: F_g = in_channels, F_l = skip_channels, intermediate channels = skip_channels // 2
        self.attention = AttentionGate(
            F_g=in_channels, 
            F_l=skip_channels, 
            F_int=max(skip_channels // 2, 8)
        )
        
        # Upsampling layer
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        # Double Conv block
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Upsample input feature map
        x_up = self.up(x)
        
        # In case dimensions are slightly off (due to odd shape rounding), interpolate to match skip connection
        if x_up.shape[2:] != skip.shape[2:]:
            x_up = nn.functional.interpolate(x_up, size=skip.shape[2:], mode='bilinear', align_corners=True)
            
        # Get attended skip connection
        skip_attn = self.attention(g=x, x=skip)
        
        # Concatenate along channel dimension and apply double conv
        concat = torch.cat([x_up, skip_attn], dim=1)
        return self.conv(concat)


class AttentionUNet(nn.Module):
    """
    Attention U-Net architecture using a pretrained encoder (e.g. EfficientNet).
    Supports Deep Supervision during training.
    """
    def __init__(
        self,
        encoder_name: str = "efficientnet-b0",
        encoder_weights: str = "imagenet",
        num_classes: int = 24,
        deep_supervision: bool = True
    ):
        super(AttentionUNet, self).__init__()
        self.deep_supervision = deep_supervision
        self.num_classes = num_classes
        
        # Initialize pretrained encoder
        self.encoder = get_encoder(
            encoder_name,
            in_channels=3,
            depth=5,
            weights=encoder_weights
        )
        
        # Get encoder channels. E.g. for efficientnet_b0, it returns [3, 16, 24, 40, 112, 320]
        enc_channels = self.encoder.out_channels
        
        # Bottom bottleneck channels
        bottleneck_ch = enc_channels[5]
        
        # Decoder configurations: out_channels for decoder blocks 4, 3, 2, 1
        dec_channels = [256, 128, 64, 32]
        
        # Decoder blocks
        self.dec4 = AttentionDecoderBlock(in_channels=bottleneck_ch, skip_channels=enc_channels[4], out_channels=dec_channels[0])
        self.dec3 = AttentionDecoderBlock(in_channels=dec_channels[0], skip_channels=enc_channels[3], out_channels=dec_channels[1])
        self.dec2 = AttentionDecoderBlock(in_channels=dec_channels[1], skip_channels=enc_channels[2], out_channels=dec_channels[2])
        self.dec1 = AttentionDecoderBlock(in_channels=dec_channels[2], skip_channels=enc_channels[1], out_channels=dec_channels[3])
        
        # Final classification head (from dec1 output to full resolution)
        self.final_up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.final_conv = nn.Conv2d(dec_channels[3], num_classes, kernel_size=1)
        
        # Deep Supervision classification heads
        if self.deep_supervision:
            self.ds4 = nn.Conv2d(dec_channels[0], num_classes, kernel_size=1)
            self.ds3 = nn.Conv2d(dec_channels[1], num_classes, kernel_size=1)
            self.ds2 = nn.Conv2d(dec_channels[2], num_classes, kernel_size=1)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor or list:
        # Encoder forward pass
        features = self.encoder(x)
        # features indices: 0 (input), 1 (H/2), 2 (H/4), 3 (H/8), 4 (H/16), 5 (H/32)
        
        # Decoder forward pass
        d4 = self.dec4(features[5], features[4]) # H/16
        d3 = self.dec3(d4, features[3])          # H/8
        d2 = self.dec2(d3, features[2])          # H/4
        d1 = self.dec1(d2, features[1])          # H/2
        
        # Final output
        out = self.final_up(d1)
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=True)
        out = self.final_conv(out)                # H, W
        
        # Deep Supervision outputs
        if self.deep_supervision and self.training:
            # Generate logits at each decoder level, upsampling to final shape (x.shape[2:])
            out_d2 = self.ds2(d2)
            out_d2 = nn.functional.interpolate(out_d2, size=x.shape[2:], mode='bilinear', align_corners=True)
            
            out_d3 = self.ds3(d3)
            out_d3 = nn.functional.interpolate(out_d3, size=x.shape[2:], mode='bilinear', align_corners=True)
            
            out_d4 = self.ds4(d4)
            out_d4 = nn.functional.interpolate(out_d4, size=x.shape[2:], mode='bilinear', align_corners=True)
            
            # Return final prediction + auxiliary predictions ordered from finest to coarsest
            return [out, out_d2, out_d3, out_d4]
            
        return out
