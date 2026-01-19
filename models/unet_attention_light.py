import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["AttUNet"]

class DepthwiseSeparableConv(nn.Module):


    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class DSDoubleConv(nn.Module):


    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class SpatialAttention(nn.Module):


    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attn = self.conv(x_cat)
        attn = self.sigmoid(attn)
        return x * attn

class DSAttDoubleConv(nn.Module):
    """
    Depthwise separable double conv + spatial attention.
    """

    def __init__(self, in_channels: int, out_channels: int, use_attention: bool = True):
        super().__init__()
        self.ds_double_conv = DSDoubleConv(in_channels, out_channels)
        self.use_attention = use_attention
        if use_attention:
            self.spatial_attn = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ds_double_conv(x)
        if self.use_attention:
            x = self.spatial_attn(x)
        return x

class Down(nn.Module):
    """
    MaxPool(2x2) + DSAttDoubleConv
    """

    def __init__(self, in_channels: int, out_channels: int, use_attention: bool = True):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DSAttDoubleConv(in_channels, out_channels, use_attention=use_attention)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.conv(x)
        return x

class Up(nn.Module):
    """
    ConvTranspose2d(2x2) ile upsampling + concat(skip) + DSAttDoubleConv
    """

    def __init__(self, in_channels: int, out_channels: int, use_attention: bool = True):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
        )

        self.conv = DSAttDoubleConv(
            in_channels=out_channels * 2,
            out_channels=out_channels,
            use_attention=use_attention,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)

        x = F.pad(
            x,
            [diff_x // 2, diff_x - diff_x // 2,
             diff_y // 2, diff_y - diff_y // 2],
        )

        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x

class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class AttUNet(nn.Module):

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 32):
        super().__init__()

        self.inc = DSAttDoubleConv(in_channels, base_channels, use_attention=False)
        self.down1 = Down(base_channels, base_channels * 2, use_attention=True)
        self.down2 = Down(base_channels * 2, base_channels * 4, use_attention=True)
        self.down3 = Down(base_channels * 4, base_channels * 8, use_attention=True)
        self.down4 = Down(base_channels * 8, base_channels * 16, use_attention=True)

        self.up1 = Up(base_channels * 16, base_channels * 8, use_attention=True)
        self.up2 = Up(base_channels * 8, base_channels * 4, use_attention=True)
        self.up3 = Up(base_channels * 4, base_channels * 2, use_attention=True)
        self.up4 = Up(base_channels * 2, base_channels, use_attention=True)

        self.outc = OutConv(base_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

if __name__ == "__main__":
    model = AttUNet(in_channels=1, out_channels=1, base_channels=32)
    x = torch.randn(4, 1, 224, 224)
    with torch.no_grad():
        y = model(x)
    print("Girdi  :", x.shape)
    print("Çıktı  :", y.shape)
    print("Parametre sayısı:", model.count_parameters())
