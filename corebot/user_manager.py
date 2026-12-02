import sys
import os
import json
import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core_bot import CoreBot, EmbeddingConfig
from redis_db import RedisClass
from data_model import UserBaseData, User, RoomOperation, UserState

class UserManager:
    """
    Class to manage users and their chat rooms.
    Provides functionality to create, update, delete users
    and create, update, delete rooms for users.
    """
    
    def __init__(self, db: RedisClass):
        self.db = db
    
    # User management methods
    def create_user(self, user: User):
        """Create a new user"""
        new_user = self.db.create_user(user)
        
        if not new_user or new_user != UserState.USER_NOT_EXIST:
            return new_user
        
        try:
            new_user['rooms'] = json.loads(new_user['rooms'])
            return User(**new_user)
        except Exception as e:
            print(f"An error occurred in create_new_user: {str(e)}")
            return None
    
    def activate_user(self, user: User):
        """Activate a user"""
        self.db.set_activate_user(user.username)

    def get_user(self, username: str):
        """Get user by ID"""
        return self.db.get_user(username)
    
    def get_user_by_status(self, status: UserState):
        """Get user by status"""
        return self.db.get_user_info_base_status(status)

    def get_user_hash_password(self, username: str):
        """Get user's hashed password"""
        return self.db.get_password_hash(username)
    
    def update_user(self, user_id, user_data):
        """Update existing user"""
        pass
    
    def delete_user(self, user_id):
        """Delete user"""
        pass
    # def user_log_interaction(self, user_id, room_id, question, answer, timestamp_begin, timestamp_end):
    # timestamp = datetime.now().isoformat()

    # log_entry = {
    #     "timestamp": timestamp,
    #     "question": question,
    #     "answer": answer,
    #     "timestamp_begin": timestamp_begin,
    #     "timestamp_end": timestamp_end
    # }

    # self.redis_db.rpush(
    #     f"user:{user_id}:logs:room:{room_id}", json.dumps(log_entry)
    # )
    # print(json.dumps(log_entry))
    def set_user_log(self, **kwargs):
        """Log user interaction"""
        user_id = kwargs.get('user_id')
        room_id = kwargs.get('room_id')
        question = kwargs.get('question')
        answer = kwargs.get('answer')
        timestamp_begin = kwargs.get('timestamp_begin')
        timestamp_end = kwargs.get('timestamp_end')

        timestamp = datetime.datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "question": question,
            "answer": answer,
            "timestamp_begin": timestamp_begin,
            "timestamp_end": timestamp_end
        }

        self.db.rpush(
            f"user:{user_id}:logs:room:{room_id}", json.dumps(log_entry)
        )
        print(json.dumps(log_entry))
    
    def get_user_logs(self, user_id, room_id, num_logs=-1):
        """Get user logs for a specific room"""
        logs = self.db.lrange(f"user:{user_id}:logs:room:{room_id}", 0, num_logs)
        logs_response = []
        for log in logs:
            tmp = json.loads(log)
            logs_response.append({
                "timestamp": tmp["timestamp"], 
                "question": tmp["question"],
                "answer": tmp["answer"]
            })
        return logs_response
     
    # Room management methods
    def create_room(self, user:User):
        """Create a new room for user"""
        
        user_info = self.db.get_user(user.username)
        if user_info is None:
            return None

        def get_next_room_id(room_list):
            # Extract room IDs from room_list
            room_ids = [room['room_id'] for room in room_list]

            # Find the minimum room ID not present in the list
            next_room_id = min(set(range(len(room_ids) + 1)) - set(room_ids))

            return next_room_id

        try:
            room_info = user_info['rooms']
            next_room = get_next_room_id(room_info)
            timestamp = datetime.now().isoformat()
            room_info.extend([{'room_id': next_room, 'name': 'New conversation', 'create_time': timestamp, 'last_time_update': timestamp}])
            user_info['rooms'] = room_info
            user_info['current_room'] = next_room
            result = self.db.update_room(user.username, user_info)
            return user_info if result else None
        except Exception as e:
            print(f"An error occurred in create_new_room: {str(e)}")
            return None
    
    def get_room(self, room_id):
        """Get room by ID"""
        pass
    
    def update_room(self, user:User, room_operation: RoomOperation):
        """Update existing room"""
        
        user_info = self.redis_db.get_user(user.username)
        if user_info is None:
            return None

        try:
            if room_operation.operation == 'remove':
                if len(user_info['rooms']) <= 1:
                    return None

                user_info['rooms'] = [ room for room in user_info['rooms'] if room['room_id'] != room_operation.room_id]
                self.db.delete(f"user:{user_info['userid']}:logs:room:{room_operation.room_id}")

            if room_operation.operation == 'update':
                print(user_info)
                for room in user_info['rooms']:
                    if room['room_id'] != room_operation.room_id:
                        continue
                    room['name'] = room_operation.new_name
                    print(user_info)
            self.db.update_room(user.username, user_info)
            
            return user_info
        except Exception as e:
            print(f"An error occurred in update_user_room: {str(e)}")
            return None

    
    def delete_room(self, room_id):
        """Delete room"""
        pass
    
    def get_user_rooms(self, user_id):
        """Get all rooms for a specific user"""
        pass
