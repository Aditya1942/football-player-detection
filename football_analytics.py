"""
⚽ Advanced Football Analytics System
=====================================

Professional-grade football analysis with:
1. High-accuracy player & ball detection (YOLO11x / RT-DETR)
2. Team classification by jersey color (K-means clustering)
3. Jersey number recognition (OCR)
4. Ball possession tracking
5. Player-ball distance calculation
6. Persistent player tracking with IDs

Designed for broadcast-quality football analysis.
"""

import os
import cv2
import torch
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any
import time
from enum import Enum

from ultralytics import YOLO
import supervision as sv
from sklearn.cluster import KMeans
import easyocr


class Team(Enum):
    """Team classification."""
    UNKNOWN = 0
    TEAM_A = 1
    TEAM_B = 2
    REFEREE = 3
    GOALKEEPER_A = 4
    GOALKEEPER_B = 5


@dataclass
class Player:
    """Detected player with all attributes."""
    track_id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    team: Team = Team.UNKNOWN
    jersey_number: Optional[str] = None
    jersey_color: Optional[Tuple[int, int, int]] = None
    distance_to_ball: float = float('inf')
    has_ball: bool = False
    position: Tuple[int, int] = (0, 0)  # center position
    velocity: Tuple[float, float] = (0, 0)


@dataclass
class Ball:
    """Detected ball."""
    bbox: Tuple[int, int, int, int]
    confidence: float
    position: Tuple[int, int] = (0, 0)
    velocity: Tuple[float, float] = (0, 0)
    possessed_by: Optional[int] = None  # track_id of player


@dataclass 
class FrameAnalysis:
    """Complete analysis for a single frame."""
    frame_number: int
    players: List[Player]
    ball: Optional[Ball]
    team_a_players: List[Player]
    team_b_players: List[Player]
    ball_possession: Optional[Team]
    closest_player_to_ball: Optional[Player]
    inference_time_ms: float


class FootballAnalytics:
    """
    Professional football analytics system.
    
    Features:
    - High-accuracy detection using YOLO11x
    - Team classification via jersey color clustering
    - Jersey number OCR
    - Ball possession tracking
    - Player tracking with persistent IDs
    """
    
    # COCO classes
    PERSON_CLASS = 0
    BALL_CLASS = 32
    
    # Ball possession threshold (pixels)
    POSSESSION_THRESHOLD = 100
    
    def __init__(
        self,
        model_size: str = "xlarge",
        device: str = None,
        enable_ocr: bool = True,
        enable_team_classification: bool = True,
        conf_threshold: float = 0.25,
        ball_conf_threshold: float = 0.15,  # Lower for small ball
        track_buffer: int = 60
    ):
        """
        Initialize the analytics system.
        
        Args:
            model_size: 'medium', 'large', 'xlarge' for accuracy
            device: 'cuda', 'mps', 'cpu' (auto-detect if None)
            enable_ocr: Enable jersey number recognition
            enable_team_classification: Enable team color classification
            conf_threshold: Detection confidence threshold
            ball_conf_threshold: Ball detection threshold (lower for small object)
            track_buffer: Frames to keep lost tracks
        """
        # Device setup
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        self.conf_threshold = conf_threshold
        self.ball_conf_threshold = ball_conf_threshold
        self.enable_ocr = enable_ocr
        self.enable_team_classification = enable_team_classification
        
        print(f"🔧 Device: {self.device}")
        
        # Load YOLO model (highest accuracy)
        model_map = {
            "medium": "yolo11m.pt",
            "large": "yolo11l.pt",
            "xlarge": "yolo11x.pt"
        }
        model_path = model_map.get(model_size, "yolo11x.pt")
        print(f"📦 Loading YOLO11-{model_size} for maximum accuracy...")
        self.model = YOLO(model_path)
        
        # Tracker
        self.tracker = sv.ByteTrack(
            track_activation_threshold=conf_threshold,
            lost_track_buffer=track_buffer,
            minimum_matching_threshold=0.8,
            frame_rate=30
        )
        
        # OCR for jersey numbers
        if enable_ocr:
            print("📝 Loading OCR model for jersey numbers...")
            self.ocr = easyocr.Reader(['en'], gpu=self.device == 'cuda')
        else:
            self.ocr = None
        
        # Team color classifier
        self.team_colors = {}  # Will be set after first frames
        self.color_classifier = None
        
        # Player history for velocity calculation
        self.player_history: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.ball_history: List[Tuple[int, int]] = []
        
        # Jersey number cache (track_id -> jersey_number)
        self.jersey_cache: Dict[int, str] = {}
        
        print("✅ Analytics system ready!")
    
    def analyze_frame(
        self,
        frame: np.ndarray,
        frame_number: int = 0
    ) -> FrameAnalysis:
        """
        Perform complete analysis on a single frame.
        
        Args:
            frame: BGR numpy array
            frame_number: Frame index for tracking
            
        Returns:
            FrameAnalysis object with all detections and classifications
        """
        start_time = time.perf_counter()
        
        # 1. Detect players and ball
        players, ball = self._detect_objects(frame)
        
        # 2. Classify teams by jersey color
        if self.enable_team_classification and len(players) > 4:
            players = self._classify_teams(frame, players)
        
        # 3. Read jersey numbers (on subset of players)
        if self.enable_ocr:
            players = self._read_jersey_numbers(frame, players)
        
        # 4. Calculate ball possession
        if ball:
            players, closest = self._calculate_ball_proximity(players, ball)
            
            # Determine which team has possession
            if closest and closest.has_ball:
                ball.possessed_by = closest.track_id
                if closest.team == Team.TEAM_A:
                    possession = Team.TEAM_A
                elif closest.team == Team.TEAM_B:
                    possession = Team.TEAM_B
                else:
                    possession = Team.UNKNOWN
            else:
                possession = None
                closest = None
        else:
            possession = None
            closest = None
        
        # 5. Separate by team
        team_a = [p for p in players if p.team == Team.TEAM_A]
        team_b = [p for p in players if p.team == Team.TEAM_B]
        
        inference_time = (time.perf_counter() - start_time) * 1000
        
        return FrameAnalysis(
            frame_number=frame_number,
            players=players,
            ball=ball,
            team_a_players=team_a,
            team_b_players=team_b,
            ball_possession=possession,
            closest_player_to_ball=closest,
            inference_time_ms=inference_time
        )
    
    def _detect_objects(
        self,
        frame: np.ndarray
    ) -> Tuple[List[Player], Optional[Ball]]:
        """Detect players and ball in frame."""
        # Run detection
        results = self.model(
            frame,
            conf=min(self.conf_threshold, self.ball_conf_threshold),
            iou=0.5,
            classes=[self.PERSON_CLASS, self.BALL_CLASS],
            device=self.device,
            verbose=False
        )[0]
        
        # Convert to supervision
        detections = sv.Detections.from_ultralytics(results)
        
        # Separate players and ball
        player_mask = detections.class_id == self.PERSON_CLASS
        ball_mask = detections.class_id == self.BALL_CLASS
        
        player_detections = detections[player_mask]
        ball_detections = detections[ball_mask]
        
        # Filter by confidence
        if len(player_detections) > 0:
            conf_mask = player_detections.confidence >= self.conf_threshold
            player_detections = player_detections[conf_mask]
        
        # Track players
        if len(player_detections) > 0:
            player_detections = self.tracker.update_with_detections(player_detections)
        
        # Create Player objects
        players = []
        for i in range(len(player_detections)):
            bbox = tuple(player_detections.xyxy[i].astype(int))
            track_id = int(player_detections.tracker_id[i]) if player_detections.tracker_id is not None else i
            
            # Calculate center position
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2
            
            # Calculate velocity from history
            velocity = self._calculate_velocity(track_id, (cx, cy))
            
            player = Player(
                track_id=track_id,
                bbox=bbox,
                confidence=float(player_detections.confidence[i]),
                position=(cx, cy),
                velocity=velocity
            )
            players.append(player)
        
        # Get ball (highest confidence if multiple)
        ball = None
        if len(ball_detections) > 0:
            best_idx = np.argmax(ball_detections.confidence)
            if ball_detections.confidence[best_idx] >= self.ball_conf_threshold:
                bbox = tuple(ball_detections.xyxy[best_idx].astype(int))
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
                
                # Ball velocity
                ball_velocity = self._calculate_ball_velocity((cx, cy))
                
                ball = Ball(
                    bbox=bbox,
                    confidence=float(ball_detections.confidence[best_idx]),
                    position=(cx, cy),
                    velocity=ball_velocity
                )
        
        return players, ball
    
    def _classify_teams(
        self,
        frame: np.ndarray,
        players: List[Player]
    ) -> List[Player]:
        """Classify players into teams based on jersey color."""
        if len(players) < 4:
            return players
        
        # Extract jersey colors (upper body region)
        colors = []
        for player in players:
            color = self._extract_jersey_color(frame, player.bbox)
            player.jersey_color = color
            colors.append(color)
        
        colors = np.array(colors)
        
        # Use K-means to cluster into 2-3 teams (2 teams + referee)
        n_clusters = min(3, len(players))
        
        if self.color_classifier is None or len(self.team_colors) == 0:
            # Initial clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(colors)
            self.color_classifier = kmeans
            
            # Assign team labels based on cluster sizes
            unique, counts = np.unique(labels, return_counts=True)
            sorted_clusters = sorted(zip(unique, counts), key=lambda x: -x[1])
            
            # Largest cluster = Team A, second = Team B, smallest might be referee
            self.team_colors = {
                sorted_clusters[0][0]: Team.TEAM_A,
                sorted_clusters[1][0]: Team.TEAM_B if len(sorted_clusters) > 1 else Team.UNKNOWN,
            }
            if len(sorted_clusters) > 2:
                self.team_colors[sorted_clusters[2][0]] = Team.REFEREE
        else:
            # Use existing classifier
            labels = self.color_classifier.predict(colors)
        
        # Assign teams to players
        for i, player in enumerate(players):
            cluster = labels[i]
            player.team = self.team_colors.get(cluster, Team.UNKNOWN)
        
        return players
    
    def _extract_jersey_color(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> Tuple[int, int, int]:
        """Extract dominant jersey color from player bounding box."""
        x1, y1, x2, y2 = bbox
        
        # Focus on upper body (top 40% of bbox)
        height = y2 - y1
        jersey_y2 = y1 + int(height * 0.4)
        
        # Add some margin
        margin_x = int((x2 - x1) * 0.1)
        
        roi = frame[y1:jersey_y2, x1+margin_x:x2-margin_x]
        
        if roi.size == 0:
            return (128, 128, 128)
        
        # Convert to HSV and get dominant color
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Calculate average color (excluding very dark/light pixels)
        mask = (hsv[:, :, 2] > 30) & (hsv[:, :, 2] < 250)
        
        if mask.sum() > 10:
            avg_color = roi[mask].mean(axis=0).astype(int)
            return tuple(avg_color)
        else:
            return tuple(roi.mean(axis=(0, 1)).astype(int))
    
    def _read_jersey_numbers(
        self,
        frame: np.ndarray,
        players: List[Player],
        max_ocr_per_frame: int = 3
    ) -> List[Player]:
        """Read jersey numbers using OCR."""
        if self.ocr is None:
            return players
        
        # Only OCR players without cached numbers
        players_to_ocr = [
            p for p in players 
            if p.track_id not in self.jersey_cache
        ][:max_ocr_per_frame]
        
        for player in players_to_ocr:
            x1, y1, x2, y2 = player.bbox
            
            # Focus on back/chest area
            height = y2 - y1
            width = x2 - x1
            
            # Skip if too small
            if width < 30 or height < 50:
                continue
            
            # Extract jersey region
            jersey_y1 = y1 + int(height * 0.15)
            jersey_y2 = y1 + int(height * 0.5)
            jersey_roi = frame[jersey_y1:jersey_y2, x1:x2]
            
            if jersey_roi.size == 0:
                continue
            
            try:
                # Run OCR
                results = self.ocr.readtext(
                    jersey_roi,
                    allowlist='0123456789',
                    detail=0,
                    paragraph=False
                )
                
                # Filter for valid jersey numbers (1-99)
                for text in results:
                    if text.isdigit() and 1 <= int(text) <= 99:
                        player.jersey_number = text
                        self.jersey_cache[player.track_id] = text
                        break
            except Exception:
                pass
        
        # Apply cached numbers
        for player in players:
            if player.track_id in self.jersey_cache:
                player.jersey_number = self.jersey_cache[player.track_id]
        
        return players
    
    def _calculate_ball_proximity(
        self,
        players: List[Player],
        ball: Ball
    ) -> Tuple[List[Player], Optional[Player]]:
        """Calculate distance from each player to the ball."""
        closest_player = None
        min_distance = float('inf')
        
        for player in players:
            # Calculate distance from player feet to ball
            # Use bottom center of bbox for feet position
            px = (player.bbox[0] + player.bbox[2]) // 2
            py = player.bbox[3]  # Bottom of bbox
            
            bx, by = ball.position
            
            distance = np.sqrt((px - bx)**2 + (py - by)**2)
            player.distance_to_ball = distance
            
            # Check if player has possession
            if distance < self.POSSESSION_THRESHOLD:
                player.has_ball = True
            
            if distance < min_distance:
                min_distance = distance
                closest_player = player
        
        return players, closest_player
    
    def _calculate_velocity(
        self,
        track_id: int,
        current_pos: Tuple[int, int]
    ) -> Tuple[float, float]:
        """Calculate player velocity from position history."""
        history = self.player_history[track_id]
        history.append(current_pos)
        
        # Keep last 5 positions
        if len(history) > 5:
            history.pop(0)
        
        if len(history) < 2:
            return (0.0, 0.0)
        
        # Calculate velocity (pixels per frame)
        dx = current_pos[0] - history[0][0]
        dy = current_pos[1] - history[0][1]
        frames = len(history) - 1
        
        return (dx / frames, dy / frames)
    
    def _calculate_ball_velocity(
        self,
        current_pos: Tuple[int, int]
    ) -> Tuple[float, float]:
        """Calculate ball velocity."""
        self.ball_history.append(current_pos)
        
        if len(self.ball_history) > 10:
            self.ball_history.pop(0)
        
        if len(self.ball_history) < 2:
            return (0.0, 0.0)
        
        dx = current_pos[0] - self.ball_history[0][0]
        dy = current_pos[1] - self.ball_history[0][1]
        frames = len(self.ball_history) - 1
        
        return (dx / frames, dy / frames)
    
    def annotate_frame(
        self,
        frame: np.ndarray,
        analysis: FrameAnalysis,
        show_jersey_numbers: bool = True,
        show_team_colors: bool = True,
        show_ball_possession: bool = True,
        show_distances: bool = False
    ) -> np.ndarray:
        """
        Draw analysis results on frame.
        
        Args:
            frame: Original frame
            analysis: FrameAnalysis from analyze_frame()
            show_jersey_numbers: Draw jersey numbers
            show_team_colors: Color-code by team
            show_ball_possession: Highlight player with ball
            show_distances: Show distance to ball
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Team colors for visualization
        team_vis_colors = {
            Team.TEAM_A: (0, 255, 0),      # Green
            Team.TEAM_B: (255, 0, 0),      # Blue
            Team.REFEREE: (0, 255, 255),   # Yellow
            Team.UNKNOWN: (200, 200, 200), # Gray
            Team.GOALKEEPER_A: (0, 200, 0),
            Team.GOALKEEPER_B: (200, 0, 0),
        }
        
        # Draw players
        for player in analysis.players:
            x1, y1, x2, y2 = player.bbox
            
            # Get color based on team
            if show_team_colors:
                color = team_vis_colors.get(player.team, (200, 200, 200))
            else:
                color = (0, 255, 0)
            
            # Thicker box if has ball
            thickness = 4 if player.has_ball else 2
            
            # Highlight player with ball
            if player.has_ball and show_ball_possession:
                # Glow effect
                cv2.rectangle(annotated, (x1-4, y1-4), (x2+4, y2+4), (0, 200, 255), 2)
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            
            # Build label
            label_parts = []
            
            if player.jersey_number and show_jersey_numbers:
                label_parts.append(f"#{player.jersey_number}")
            else:
                label_parts.append(f"ID:{player.track_id}")
            
            if show_distances and player.distance_to_ball < 500:
                label_parts.append(f"{player.distance_to_ball:.0f}px")
            
            label = " ".join(label_parts)
            
            # Draw label
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw ball
        if analysis.ball:
            bx, by = analysis.ball.position
            x1, y1, x2, y2 = analysis.ball.bbox
            radius = max((x2 - x1), (y2 - y1)) // 2 + 5
            
            # Ball glow effect
            cv2.circle(annotated, (bx, by), radius + 10, (0, 100, 255), 2)
            cv2.circle(annotated, (bx, by), radius + 5, (0, 150, 255), 2)
            cv2.circle(annotated, (bx, by), radius, (0, 0, 255), 3)
            
            cv2.putText(annotated, "BALL", (bx - 20, by - radius - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw possession info
        if show_ball_possession:
            possession_text = "Possession: "
            if analysis.ball_possession == Team.TEAM_A:
                possession_text += "TEAM A"
                pcolor = team_vis_colors[Team.TEAM_A]
            elif analysis.ball_possession == Team.TEAM_B:
                possession_text += "TEAM B"
                pcolor = team_vis_colors[Team.TEAM_B]
            else:
                possession_text += "CONTESTED"
                pcolor = (200, 200, 200)
            
            cv2.putText(annotated, possession_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, pcolor, 2)
            
            if analysis.closest_player_to_ball:
                closest = analysis.closest_player_to_ball
                num = closest.jersey_number or f"ID:{closest.track_id}"
                cv2.putText(annotated, f"Ball: {num}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Draw stats
        cv2.putText(annotated, f"Players: {len(analysis.players)}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated, f"Team A: {len(analysis.team_a_players)} | Team B: {len(analysis.team_b_players)}",
                   (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated, f"FPS: {1000/analysis.inference_time_ms:.1f}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return annotated
    
    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        show_preview: bool = False,
        show_jersey_numbers: bool = True,
        show_team_colors: bool = True,
        show_ball_possession: bool = True
    ) -> Dict[str, Any]:
        """
        Process entire video with full analytics.
        
        Args:
            video_path: Input video path
            output_path: Output video path (auto-generated if None)
            show_preview: Display live preview
            show_jersey_numbers: Annotate jersey numbers
            show_team_colors: Color-code teams
            show_ball_possession: Show possession info
            
        Returns:
            Statistics dictionary
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
        
        if output_path is None:
            os.makedirs("output", exist_ok=True)
            name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = f"output/{name}_analytics.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Stats
        frame_count = 0
        possession_stats = {Team.TEAM_A: 0, Team.TEAM_B: 0, Team.UNKNOWN: 0}
        total_time = 0
        
        print("🔵 Processing with full analytics...")
        
        try:
            from tqdm import tqdm
            pbar = tqdm(total=total_frames, desc="Analyzing", unit="frame")
        except:
            pbar = None
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Analyze frame
                analysis = self.analyze_frame(frame, frame_count)
                total_time += analysis.inference_time_ms
                
                # Track possession
                if analysis.ball_possession:
                    possession_stats[analysis.ball_possession] += 1
                else:
                    possession_stats[Team.UNKNOWN] += 1
                
                # Annotate
                annotated = self.annotate_frame(
                    frame, analysis,
                    show_jersey_numbers=show_jersey_numbers,
                    show_team_colors=show_team_colors,
                    show_ball_possession=show_ball_possession
                )
                
                if show_preview:
                    cv2.imshow('Football Analytics (Q to quit)', annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                out.write(annotated)
                
                if pbar:
                    pbar.update(1)
                    
        finally:
            cap.release()
            out.release()
            if show_preview:
                cv2.destroyAllWindows()
            if pbar:
                pbar.close()
        
        # Calculate final stats
        total_possession = sum(possession_stats.values())
        stats = {
            "total_frames": frame_count,
            "avg_fps": round(1000 / (total_time / frame_count), 1) if frame_count > 0 else 0,
            "possession": {
                "team_a": round(possession_stats[Team.TEAM_A] / total_possession * 100, 1) if total_possession > 0 else 0,
                "team_b": round(possession_stats[Team.TEAM_B] / total_possession * 100, 1) if total_possession > 0 else 0,
                "contested": round(possession_stats[Team.UNKNOWN] / total_possession * 100, 1) if total_possession > 0 else 0,
            },
            "jersey_numbers_detected": len(self.jersey_cache),
            "output_path": output_path
        }
        
        print(f"\n✅ Analysis complete!")
        print(f"📊 Average FPS: {stats['avg_fps']}")
        print(f"⚽ Possession: Team A {stats['possession']['team_a']}% | Team B {stats['possession']['team_b']}%")
        print(f"👕 Jersey numbers detected: {stats['jersey_numbers_detected']}")
        print(f"📁 Output: {output_path}")
        
        return stats


if __name__ == "__main__":
    # Demo
    print("⚽ Football Analytics System")
    print("="*50)
    
    analytics = FootballAnalytics(
        model_size="large",  # Use xlarge for best accuracy
        enable_ocr=True,
        enable_team_classification=True
    )
    
    print("\nUsage:")
    print("  analytics = FootballAnalytics(model_size='xlarge')")
    print("  stats = analytics.process_video('match.mp4')")
