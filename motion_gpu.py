import math

import numpy as np
from PIL import Image


class CudaMotion:
    def __init__(self, motion, device):
        import torch

        self.torch = torch
        self.motion = motion
        self.device = torch.device(device)
        self.name = torch.cuda.get_device_name(self.device)
        self.photo = self.tensor(np.array(motion.photo), torch.float32)
        self.mask = self.tensor(np.array(motion.mask), torch.float32).unsqueeze(-1) / 255
        height, width = self.photo.shape[:2]
        self.y, self.x = torch.meshgrid(
            torch.arange(height, device=self.device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=self.device, dtype=torch.float32) + 0.5,
            indexing="ij")

    def tensor(self, values, dtype):
        return self.torch.as_tensor(values, dtype=dtype, device=self.device)

    def source(self, photo):
        if photo is self.motion.photo:
            return self.photo
        return self.tensor(np.array(photo), self.torch.float32)

    def finish(self, moved, photo):
        torch = self.torch
        result = photo + (moved - photo) * self.mask
        result = result.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        return Image.fromarray(result)

    def warp(self, photo, mesh):
        torch = self.torch
        source = self.source(photo)
        height, width = source.shape[:2]
        cells = self.tensor([(*box, *quad) for box, quad in mesh], torch.float32)
        rights = torch.unique(cells[:, 2], sorted=True)
        bottoms = torch.unique(cells[:, 3], sorted=True)
        col = torch.searchsorted(rights, self.x.contiguous()).clamp(max=len(rights) - 1)
        row = torch.searchsorted(bottoms, self.y.contiguous()).clamp(max=len(bottoms) - 1)
        cell = cells[row * len(rights) + col]
        u = (self.x - cell[..., 0]) / (cell[..., 2] - cell[..., 0])
        v = (self.y - cell[..., 1]) / (cell[..., 3] - cell[..., 1])
        quad = cell[..., 4:].reshape(height, width, 4, 2)
        top = quad[..., 0, :] * (1 - u[..., None]) + quad[..., 3, :] * u[..., None]
        bottom = quad[..., 1, :] * (1 - u[..., None]) + quad[..., 2, :] * u[..., None]
        coordinates = top * (1 - v[..., None]) + bottom * v[..., None]
        valid = ((self.x >= cell[..., 0]) & (self.x < cell[..., 2]) &
                 (self.y >= cell[..., 1]) & (self.y < cell[..., 3]) &
                 (coordinates[..., 0] >= 0) & (coordinates[..., 0] < width) &
                 (coordinates[..., 1] >= 0) & (coordinates[..., 1] < height))
        grid = coordinates * self.tensor([2 / width, 2 / height], torch.float32) - 1
        # Sample premultiplied RGBA to avoid color fringes at transparent edges.
        premultiplied = torch.cat((source[..., :3] * source[..., 3:] / 255, source[..., 3:]), dim=-1)
        sampled = torch.nn.functional.grid_sample(
            premultiplied.permute(2, 0, 1).unsqueeze(0), grid.unsqueeze(0),
            mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
        rgb = sampled[..., :3] * 255 / sampled[..., 3:].clamp(min=1)
        moved = torch.cat((rgb, sampled[..., 3:]), dim=-1)
        moved = source + (moved - source) * sampled[..., 3:] / 255
        moved = torch.where(valid[..., None], moved, source)
        return self.finish(moved, source)

    def overlay(self, photo, i, frames):
        torch = self.torch
        source = self.source(photo)
        height, width = source.shape[:2]
        light = torch.zeros((height * width,), device=self.device)
        if self.motion.effect == "细雨朦朦":
            drops = self.tensor(self.motion.raindrops, torch.float32)
            if len(drops):
                offsets = torch.arange(int(drops[:, 2].max().item()), device=self.device,
                                       dtype=torch.float32)
                angle = math.radians(self.motion.params.get("angle", 0.0))
                dx, dy = math.sin(angle), math.cos(angle)
                phase = torch.tensor((i % frames) / frames, device=self.device)
                bx0, by0, bx1, by1 = self.motion.bounds
                bw, bh = bx1 - bx0, by1 - by0
                travel = drops[:, 3] * phase
                x0 = torch.remainder(drops[:, 0] - bx0 + dx * travel, bw)
                y0 = torch.remainder(drops[:, 1] - by0 + dy * travel, bh)
                xs = bx0 + torch.remainder(torch.round(x0[:, None] + dx * offsets[None, :]),
                                           bw).long()
                ys = by0 + torch.remainder(torch.round(y0[:, None] + dy * offsets[None, :]),
                                           bh).long()
                values = drops[:, 4, None].expand_as(ys)
                valid = offsets[None, :] < drops[:, 2, None]
                light.scatter_reduce_(0, (ys * width + xs)[valid], values[valid], reduce="amax")
            opacity = light.reshape(height, width, 1) / 255
            color = self.tensor([210, 225, 255], torch.float32)
            alpha = source[..., 3:] / 255
            rgb = ((1 - opacity) * alpha * source[..., :3] + opacity * color)
            rgb /= (alpha + opacity * (1 - alpha)).clamp(min=1e-8)
        else:
            phase = math.tau * (i % frames) / frames * self.motion.params.get("speed", 1.0)
            radius = max(1, round(min(width, height) / 500))
            ray_length = max(5, round(min(width, height) / 50 * self.motion.params.get("ray_length", 1.0)))
            for stars, large in ((self.motion.stars, False), (self.motion.large_stars, True)):
                if not stars:
                    continue
                points = self.tensor(stars, torch.float32)
                intensity = self.motion.strength * ((1 + torch.cos(points[:, 2] + points[:, 3] * phase)) / 2) ** 2
                brightness = torch.round(255 * (1 - (1 - intensity) ** 2))
                extent = math.ceil(ray_length * 1.3) if large else radius * 2
                axis = torch.arange(-extent, extent + 1, device=self.device)
                dy, dx = torch.meshgrid(axis, axis, indexing="ij")
                if large:
                    length = torch.round(ray_length * points[:, 4, None, None]).clamp(min=3)
                    core = torch.round(length / 6).clamp(min=1)
                    shape = ((dx.abs() / length + dy.abs() / core <= 1) |
                             (dy.abs() / length + dx.abs() / core <= 1))
                    values = shape * (brightness[:, None, None] * 2 // 3)
                    values = torch.where(dx * dx + dy * dy <= core * core,
                                         brightness[:, None, None], values)
                    halo = brightness[:, None, None] * 0.3 * torch.exp(
                        -(dx * dx + dy * dy) / (2 * (length / 5) ** 2))
                    values = torch.maximum(values, halo)
                else:
                    shape = (dx == 0) | (dy == 0)
                    values = shape * (brightness[:, None, None] // 3)
                    values = torch.where(dx * dx + dy * dy <= radius * radius,
                                         brightness[:, None, None], values)
                xs = points[:, 0, None, None].long() + dx
                ys = points[:, 1, None, None].long() + dy
                valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
                light.scatter_reduce_(0, (ys * width + xs)[valid], values[valid], reduce="amax")
            rgb = source[..., :3] + (255 - source[..., :3]) * light.reshape(height, width, 1) / 255
        moved = torch.cat((rgb, source[..., 3:]), dim=-1)
        return self.finish(moved, source)
