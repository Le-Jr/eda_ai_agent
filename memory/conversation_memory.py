"""
Conversation memory for the EDA agent.
"""

import sqlite3
import json
import os
from typing import List, Dict, Any
from datetime import datetime

class ConversationMemory:
    """
    Manages conversation history and context for the EDA agent.
    """

    def __init__(self, db_path: str = "conversation_memory.db"):
        """
        Initialize the conversation memory.

        Args:
            db_path (str): Path to the SQLite database file
        """
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """
        Initialize the database tables.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Create conversations table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                role TEXT NOT NULL,
                content TEXT NOT NULL
            )
        ''')

        # Create analysis cache table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analysis_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                dataset_hash TEXT NOT NULL,
                analysis_type TEXT NOT NULL,
                question TEXT,
                result TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def add_message(self, session_id: str, role: str, content: str):
        """
        Add a message to the conversation history.

        Args:
            session_id (str): Session identifier
            role (str): Role (user, assistant, system)
            content (str): Message content
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO conversations (session_id, role, content)
            VALUES (?, ?, ?)
        ''', (session_id, role, content))

        conn.commit()
        conn.close()

    def get_conversation_history(self, session_id: str, limit: int = 10) -> List[Dict[str, str]]:
        """
        Retrieve conversation history for a session.

        Args:
            session_id (str): Session identifier
            limit (int): Maximum number of messages to retrieve

        Returns:
            List[Dict[str, str]]: List of messages
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Ensure limit is a sensible positive integer to avoid SQL errors
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 10
        # Enforce sensible bounds to avoid excessive queries or negative values
        if limit <= 0:
            limit = 10
        elif limit > 1000:
            limit = 1000

        cursor.execute('''
            SELECT role, content, timestamp
            FROM conversations
            WHERE session_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (session_id, limit))
        
        rows = cursor.fetchall()
        conn.close()
        
        # Reverse to get chronological order
        history = []
        for row in reversed(rows):
            history.append({
                'role': row[0],
                'content': row[1],
                'timestamp': row[2]
            })
        
        return history
    
    def cache_analysis(self, session_id: str, dataset_hash: str, analysis_type: str, 
                      question: str, result: Any):
        """
        Cache an analysis result.
        
        Args:
            session_id (str): Session identifier
            dataset_hash (str): Hash of the dataset
            analysis_type (str): Type of analysis
            question (str): Question that triggered the analysis
            result (Any): Analysis result
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO analysis_cache (session_id, dataset_hash, analysis_type, question, result)
            VALUES (?, ?, ?, ?, ?)
        ''', (session_id, dataset_hash, analysis_type, question, json.dumps(result)))
        
        conn.commit()
        conn.close()
    
    def get_cached_analysis(self, session_id: str, dataset_hash: str, analysis_type: str, 
                           question: str) -> Any:
        """
        Retrieve a cached analysis result.
        
        Args:
            session_id (str): Session identifier
            dataset_hash (str): Hash of the dataset
            analysis_type (str): Type of analysis
            question (str): Question that triggered the analysis
            
        Returns:
            Any: Cached analysis result or None if not found
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT result
            FROM analysis_cache
            WHERE session_id = ? AND dataset_hash = ? AND analysis_type = ? AND question = ?
            ORDER BY timestamp DESC
            LIMIT 1
        ''', (session_id, dataset_hash, analysis_type, question))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return json.loads(row[0])
        return None
    
    def clear_session_memory(self, session_id: str):
        """
        Clear all memory for a specific session.
        
        Args:
            session_id (str): Session identifier
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM conversations WHERE session_id = ?', (session_id,))
        cursor.execute('DELETE FROM analysis_cache WHERE session_id = ?', (session_id,))
        
        conn.commit()
        conn.close()

# Global instance
conversation_memory = ConversationMemory()