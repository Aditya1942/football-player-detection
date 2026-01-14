#!/usr/bin/env python3
"""
⚽ Football Analytics - Professional Match Analysis
====================================================

Detect players, identify jersey numbers, track ball possession,
and classify teams automatically.

Usage:
    # Full analysis (best accuracy)
    python run_analytics.py --video match.mp4
    
    # With player names database
    python run_analytics.py --video match.mp4 --roster team_roster.json
    
    # Faster processing
    python run_analytics.py --video match.mp4 --fast
"""

import argparse
import json
import os
from football_analytics import FootballAnalytics


def load_roster(roster_path: str) -> dict:
    """
    Load team roster from JSON file.
    
    Expected format:
    {
        "team_a": {
            "name": "Manchester United",
            "players": {
                "7": "Cristiano Ronaldo",
                "10": "Marcus Rashford",
                ...
            }
        },
        "team_b": {
            "name": "Liverpool",
            "players": {
                "11": "Mohamed Salah",
                ...
            }
        }
    }
    """
    if not roster_path or not os.path.exists(roster_path):
        return {}
    
    with open(roster_path, 'r') as f:
        return json.load(f)


def create_sample_roster():
    """Create a sample roster file."""
    sample = {
        "team_a": {
            "name": "Team A",
            "color_hint": "red",  # Optional hint for team classification
            "players": {
                "1": "Goalkeeper A",
                "2": "Defender 1",
                "3": "Defender 2",
                "4": "Defender 3",
                "5": "Defender 4",
                "6": "Midfielder 1",
                "7": "Midfielder 2",
                "8": "Midfielder 3",
                "9": "Forward 1",
                "10": "Forward 2",
                "11": "Forward 3"
            }
        },
        "team_b": {
            "name": "Team B",
            "color_hint": "blue",
            "players": {
                "1": "Goalkeeper B",
                "2": "Defender 1",
                "3": "Defender 2",
                "4": "Defender 3", 
                "5": "Defender 4",
                "6": "Midfielder 1",
                "7": "Midfielder 2",
                "8": "Midfielder 3",
                "9": "Forward 1",
                "10": "Forward 2",
                "11": "Forward 3"
            }
        }
    }
    return sample


def main():
    parser = argparse.ArgumentParser(
        description="⚽ Football Analytics - Professional Match Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Full analysis with best accuracy
    python run_analytics.py --video match.mp4
    
    # With team roster for player names
    python run_analytics.py --video match.mp4 --roster teams.json
    
    # Generate sample roster file
    python run_analytics.py --sample-roster > teams.json
    
    # Faster processing (lower accuracy)
    python run_analytics.py --video match.mp4 --fast
    
    # Disable OCR for speed
    python run_analytics.py --video match.mp4 --no-ocr
"""
    )
    
    # Input
    parser.add_argument("--video", type=str, help="Input video file")
    parser.add_argument("--stream", type=str, help="Stream URL")
    
    # Roster
    parser.add_argument("--roster", type=str, help="Team roster JSON file")
    parser.add_argument("--sample-roster", action="store_true",
                        help="Print sample roster JSON and exit")
    
    # Model options
    parser.add_argument("--model", type=str, default="xlarge",
                        choices=["medium", "large", "xlarge"],
                        help="Model size (default: xlarge for best accuracy)")
    parser.add_argument("--fast", action="store_true",
                        help="Use faster settings (medium model, no OCR)")
    
    # Features
    parser.add_argument("--no-ocr", action="store_true",
                        help="Disable jersey number OCR")
    parser.add_argument("--no-teams", action="store_true",
                        help="Disable team classification")
    
    # Detection thresholds
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Player confidence threshold (default: 0.25)")
    parser.add_argument("--ball-conf", type=float, default=0.15,
                        help="Ball confidence threshold (default: 0.15)")
    
    # Output
    parser.add_argument("--output", type=str, help="Output video path")
    parser.add_argument("--preview", action="store_true",
                        help="Show live preview")
    parser.add_argument("--no-jersey", action="store_true",
                        help="Hide jersey numbers in output")
    parser.add_argument("--no-possession", action="store_true",
                        help="Hide possession info")
    
    args = parser.parse_args()
    
    # Sample roster
    if args.sample_roster:
        print(json.dumps(create_sample_roster(), indent=2))
        return
    
    # Require video or stream
    if not args.video and not args.stream:
        parser.print_help()
        print("\n❌ Error: --video or --stream required")
        return
    
    # Apply fast preset
    model_size = args.model
    enable_ocr = not args.no_ocr
    enable_teams = not args.no_teams
    
    if args.fast:
        model_size = "medium"
        enable_ocr = False
        print("⚡ Fast mode: medium model, OCR disabled")
    
    # Load roster
    roster = load_roster(args.roster)
    if roster:
        print(f"📋 Loaded roster: {roster.get('team_a', {}).get('name', 'Team A')} vs {roster.get('team_b', {}).get('name', 'Team B')}")
    
    # Initialize analytics
    print("\n" + "="*60)
    print("⚽ FOOTBALL ANALYTICS - PROFESSIONAL MATCH ANALYSIS")
    print("="*60)
    
    analytics = FootballAnalytics(
        model_size=model_size,
        enable_ocr=enable_ocr,
        enable_team_classification=enable_teams,
        conf_threshold=args.conf,
        ball_conf_threshold=args.ball_conf
    )
    
    # Process
    try:
        if args.video:
            stats = analytics.process_video(
                video_path=args.video,
                output_path=args.output,
                show_preview=args.preview,
                show_jersey_numbers=not args.no_jersey,
                show_ball_possession=not args.no_possession
            )
        elif args.stream:
            print("🔴 Streaming mode not yet implemented for analytics")
            return
        
        # Print final stats
        print("\n" + "="*60)
        print("📊 MATCH STATISTICS")
        print("="*60)
        print(f"Total Frames Analyzed: {stats['total_frames']}")
        print(f"Average Processing FPS: {stats['avg_fps']}")
        print(f"\n⚽ Ball Possession:")
        print(f"   Team A: {stats['possession']['team_a']}%")
        print(f"   Team B: {stats['possession']['team_b']}%")
        print(f"   Contested: {stats['possession']['contested']}%")
        print(f"\n👕 Jersey Numbers Detected: {stats['jersey_numbers_detected']}")
        
        # Map jersey numbers to names if roster provided
        if roster and analytics.jersey_cache:
            print("\n🏃 Players Identified:")
            for track_id, jersey_num in analytics.jersey_cache.items():
                # Check both teams
                name = None
                for team_key in ['team_a', 'team_b']:
                    if team_key in roster:
                        players = roster[team_key].get('players', {})
                        if jersey_num in players:
                            name = players[jersey_num]
                            team_name = roster[team_key].get('name', team_key.upper())
                            print(f"   #{jersey_num}: {name} ({team_name})")
                            break
                if name is None:
                    print(f"   #{jersey_num}: Unknown Player")
        
        print(f"\n📁 Output saved to: {stats['output_path']}")
        
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
